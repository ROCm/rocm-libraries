// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// How hip::SolutionAdapter loads code objects from files. On Windows a path of
// MAX_PATH characters or more cannot be opened by hipModuleLoad, so the
// adapter reads such a file itself and loads it with hipModuleLoadData. These
// tests reach that path on any platform by giving the adapter a resolvePath
// that sends it to a different file, the way longPathSafe does on Windows.
//
// The HIP calls are fakes, so no GPU is needed. Like the HIP runtime, the fake
// hipModuleLoadData keeps the caller's pointer rather than a copy, and checks
// the image again when the module is unloaded.

#include <Tensile/hip/HipSolutionAdapter.hpp>

#include <gtest/gtest.h>

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <new>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <unistd.h>

// The allocation-failure tests replace the global operator new, which the
// sanitizers also replace, so they are left out of sanitizer builds.
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
#define TENSILELITE_SANITIZED_ALLOCATOR 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer) \
    || __has_feature(memory_sanitizer)
#define TENSILELITE_SANITIZED_ALLOCATOR 1
#endif
#endif

namespace
{
    // When 0 or more, the number of allocations to let through before one
    // fails with std::bad_alloc. -1 lets every allocation through. The
    // replacement applies to the whole test program, and is a pass-through
    // until a test arms it.
    std::atomic<long> allocationsBeforeFailure{-1};
}

#ifndef TENSILELITE_SANITIZED_ALLOCATOR
void* operator new(std::size_t size)
{
    if(allocationsBeforeFailure.load(std::memory_order_relaxed) >= 0
       && allocationsBeforeFailure.fetch_sub(1, std::memory_order_relaxed) == 0)
        throw std::bad_alloc();
    if(void* p = std::malloc(size == 0 ? 1 : size))
        return p;
    throw std::bad_alloc();
}

void* operator new[](std::size_t size)
{
    return ::operator new(size);
}

void operator delete(void* p) noexcept
{
    std::free(p);
}

void operator delete[](void* p) noexcept
{
    std::free(p);
}

void operator delete(void* p, std::size_t) noexcept
{
    std::free(p);
}

void operator delete[](void* p, std::size_t) noexcept
{
    std::free(p);
}
#endif

namespace fs = std::filesystem;

using TensileLite::hip::SolutionAdapter;

namespace
{
    const char codeObjectBytes[] = "a stand-in for a code object";

    // Opens `path` + ".real", so a file the adapter is asked for by its
    // original name can only be reached through the redirected path.
    fs::path redirect(std::string const& path)
    {
        return fs::path(path + ".real");
    }

    struct FakeModules
    {
        std::map<hipModule_t, std::unique_ptr<int>> live;
        std::map<hipModule_t, const char*>          images;
        unsigned                                    pathLoads            = 0;
        unsigned                                    dataLoads            = 0;
        unsigned                                    modulesFromData      = 0;
        unsigned                                    imagesIntactAtUnload = 0;
        hipError_t                                  failNextDataLoad     = hipSuccess;
        hipError_t                                  lastError            = hipSuccess;
        // When 0 or more, the number of path loads to let through before one
        // fails with hipErrorOutOfMemory. -1 lets every path load through.
        int pathLoadsBeforeFailure = -1;
        // Error the next path load returns instead of loading, like failNextDataLoad.
        hipError_t failNextPathLoad = hipSuccess;
        // Runs once, inside the path load numbered `hookAtPathLoad` (1-based), before
        // it loads. Stands in for another thread acting while the adapter loads a
        // module without holding its lock.
        unsigned              hookAtPathLoad = 0;
        std::function<void()> pathLoadHook;
        // The file name each module was loaded from by path.
        std::map<hipModule_t, std::string> fileOf;
        // Kernels that only the named file holds. A lookup of one in a module
        // loaded from another file fails with hipErrorNotFound and sets the
        // last error, as HIP does. Every module holds every other kernel.
        std::map<std::string, std::string> kernelFile;
        unsigned                           failedLookups = 0;
    };

    FakeModules* fake = nullptr;

    // The HIP calls are C functions that never throw, so the fakes standing in
    // for them pause any armed allocation failure while they run.
    struct NoInjectedFailure
    {
        long saved = allocationsBeforeFailure.exchange(-1);
        ~NoInjectedFailure()
        {
            allocationsBeforeFailure = saved;
        }
    };

    bool holdsCodeObject(const char* image)
    {
        return std::memcmp(image, codeObjectBytes, sizeof(codeObjectBytes)) == 0;
    }

    hipModule_t newModule()
    {
        auto storage = std::make_unique<int>(0);
        auto module  = reinterpret_cast<hipModule_t>(storage.get());
        fake->live.emplace(module, std::move(storage));
        return module;
    }

    // Opens the path it is given, as the runtime does.
    hipError_t fakeLoad(hipModule_t* module, const char* path)
    {
        NoInjectedFailure noFailure;
        ++fake->pathLoads;
        if(fake->pathLoads == fake->hookAtPathLoad && fake->pathLoadHook)
            std::exchange(fake->pathLoadHook, nullptr)();
        if(fake->pathLoadsBeforeFailure >= 0 && fake->pathLoadsBeforeFailure-- == 0)
        {
            fake->lastError = hipErrorOutOfMemory;
            return hipErrorOutOfMemory;
        }
        if(fake->failNextPathLoad != hipSuccess)
        {
            fake->lastError = std::exchange(fake->failNextPathLoad, hipSuccess);
            return fake->lastError;
        }
        std::ifstream file(path, std::ios::binary);
        if(!file)
        {
            fake->lastError = hipErrorFileNotFound;
            return hipErrorFileNotFound;
        }
        *module               = newModule();
        fake->fileOf[*module] = fs::path(path).filename().string();
        return hipSuccess;
    }

    hipError_t fakeLoadData(hipModule_t* module, const void* image)
    {
        NoInjectedFailure noFailure;
        ++fake->dataLoads;
        if(fake->failNextDataLoad != hipSuccess)
        {
            fake->lastError = std::exchange(fake->failNextDataLoad, hipSuccess);
            return fake->lastError;
        }
        auto const* bytes = static_cast<const char*>(image);
        EXPECT_TRUE(holdsCodeObject(bytes)) << "the image loaded is not the file's contents";
        *module               = newModule();
        fake->images[*module] = bytes;
        ++fake->modulesFromData;
        return hipSuccess;
    }

    hipError_t fakeUnload(hipModule_t module)
    {
        NoInjectedFailure noFailure;
        auto              image = fake->images.find(module);
        if(image != fake->images.end())
        {
            if(holdsCodeObject(image->second))
                ++fake->imagesIntactAtUnload;
            fake->images.erase(image);
        }
        EXPECT_EQ(fake->live.erase(module), 1u) << "double or unowned module unload";
        return hipSuccess;
    }

    hipError_t fakeGetLastError()
    {
        NoInjectedFailure noFailure;
        return std::exchange(fake->lastError, hipSuccess);
    }

    // Every module holds every kernel not in kernelFile; the function handle is
    // the module's.
    hipError_t fakeGetFunction(hipFunction_t* function, hipModule_t module, const char* name)
    {
        NoInjectedFailure noFailure;
        EXPECT_EQ(fake->live.count(module), 1u) << "a kernel was looked up in an unloaded module";
        auto only = fake->kernelFile.find(name);
        if(only != fake->kernelFile.end())
        {
            auto file = fake->fileOf.find(module);
            if(file == fake->fileOf.end() || file->second != only->second)
            {
                ++fake->failedLookups;
                fake->lastError = hipErrorNotFound;
                return hipErrorNotFound;
            }
        }
        *function = reinterpret_cast<hipFunction_t>(module);
        return hipSuccess;
    }

    class SolutionAdapterModuleLoad : public ::testing::Test
    {
    protected:
        fs::path    dir;
        FakeModules modules;
        // Same-sized allocations made while modules are loaded, so a freed
        // image would most likely be reused and overwritten before the unload
        // check reads it. AddressSanitizer reports the read either way.
        std::vector<std::vector<char>> scribbles;

        void SetUp() override
        {
            dir = fs::temp_directory_path()
                  / ("tensilelite-module-load-" + std::to_string(getpid()) + "-"
                     + ::testing::UnitTest::GetInstance()->current_test_info()->name());
            fs::create_directories(dir);
            fake = &modules;
        }

        void TearDown() override
        {
            EXPECT_TRUE(modules.live.empty()) << "the adapter leaked module handles";
            fake = nullptr;
            std::error_code ec;
            fs::remove_all(dir, ec);
        }

        std::string writeCodeObject(std::string const& name)
        {
            std::ofstream out(dir / name, std::ios::binary);
            out.write(codeObjectBytes, sizeof(codeObjectBytes));
            EXPECT_TRUE(out.good()) << "cannot write " << (dir / name).string();
            return (dir / name).string();
        }

        std::string path(std::string const& name) const
        {
            return (dir / name).string();
        }

        void scribble()
        {
            for(int i = 0; i < 64; ++i)
                scribbles.emplace_back(sizeof(codeObjectBytes), '#');
        }

        static SolutionAdapter::ModuleApi api(bool redirected)
        {
            SolutionAdapter::ModuleApi api{fakeLoad, fakeUnload, fakeGetLastError, fakeLoadData};
            if(redirected)
                api.resolvePath = redirect;
            api.getFunction = fakeGetFunction;
            return api;
        }

        // Runs `load` on a fresh adapter with its first allocation failing,
        // then its second, and so on, until a run gets through without a
        // failure. `prepare` runs first with every allocation let through.
        // After each run, every module the fake HIP loaded from memory must
        // have been unloaded, with its image still intact at that point.
        // `reuse`, if given, runs on the same adapter after each attempt, with
        // every allocation let through, as a caller that goes on using the adapter.
        template <typename Prepare, typename Load>
        void sweepAllocationFailures(Prepare                                prepare,
                                     Load                                   load,
                                     std::function<void(SolutionAdapter&)> reuse = nullptr)
        {
#ifdef TENSILELITE_SANITIZED_ALLOCATOR
            GTEST_SKIP() << "the sanitizer replaces operator new";
#endif
            for(long n = 0; n < 10000; ++n)
            {
                FakeModules attempt;
                fake        = &attempt;
                bool failed = false;
                {
                    SolutionAdapter adapter(api(true));
                    prepare(adapter);
                    allocationsBeforeFailure = n;
                    try
                    {
                        load(adapter);
                    }
                    catch(std::bad_alloc const&)
                    {
                    }
                    failed = allocationsBeforeFailure.exchange(-1) == -1;
                    if(reuse)
                        reuse(adapter);
                }
                fake = &modules;

                EXPECT_TRUE(attempt.live.empty())
                    << "with allocation " << n << " failing, a module was never unloaded";
                EXPECT_EQ(attempt.imagesIntactAtUnload, attempt.modulesFromData)
                    << "with allocation " << n
                    << " failing, an image was released before its module was unloaded";
                if(!failed || HasFailure())
                    return;
            }
            FAIL() << "the load never ran without reaching an injected failure";
        }
    };
} // namespace

TEST_F(SolutionAdapterModuleLoad, UnchangedPathGoesToModuleLoad)
{
    auto const file = writeCodeObject("plain.co");
    {
        SolutionAdapter adapter(api(false));
        EXPECT_EQ(adapter.loadCodeObjectFile(file), hipSuccess);
    }
    EXPECT_EQ(modules.pathLoads, 1u);
    EXPECT_EQ(modules.dataLoads, 0u);
}

TEST_F(SolutionAdapterModuleLoad, RedirectedPathLoadsFromMemoryAndKeepsTheImage)
{
    writeCodeObject("library.co.real");
    {
        SolutionAdapter adapter(api(true));
        EXPECT_EQ(adapter.loadCodeObjectFile(path("library.co")), hipSuccess);
        scribble();
    }
    EXPECT_EQ(modules.pathLoads, 0u) << "the runtime was handed the original path";
    EXPECT_EQ(modules.dataLoads, 1u);
    EXPECT_EQ(modules.imagesIntactAtUnload, 1u)
        << "the image passed to hipModuleLoadData was released before its module";
}

TEST_F(SolutionAdapterModuleLoad, RedirectedPathReportsAMissingOrEmptyFile)
{
    std::ofstream(dir / "empty.co.real").close();
    SolutionAdapter adapter(api(true));

    EXPECT_EQ(adapter.loadCodeObjectFile(path("missing.co")), hipErrorFileNotFound);
    EXPECT_EQ(adapter.loadCodeObjectFile(path("empty.co")), hipErrorInvalidImage);
    EXPECT_EQ(modules.dataLoads, 0u);
    EXPECT_EQ(modules.pathLoads, 0u);
}

TEST_F(SolutionAdapterModuleLoad, RotationCopiesKeepTheirImages)
{
    writeCodeObject("library.co.real");
    {
        SolutionAdapter adapter(api(true));
        ASSERT_EQ(adapter.loadCodeObjectFile(path("library.co")), hipSuccess);
        ASSERT_EQ(adapter.loadCodeObjectFileExtraCopies(path("library.co"), 2), hipSuccess);
        scribble();
    }
    EXPECT_EQ(modules.dataLoads, 3u);
    EXPECT_EQ(modules.imagesIntactAtUnload, 3u)
        << "an image was released before its module was unloaded";
}

// A load that fails with hipErrorLaunchFailure makes the adapter unload every
// module, reload the helper kernels, and retry. Each image must last until its
// own module is unloaded, there and when the adapter is destroyed.
TEST_F(SolutionAdapterModuleLoad, RecoveryReleasesImagesOnlyAfterUnload)
{
    writeCodeObject("first.co.real");
    writeCodeObject("second.co.real");
    writeCodeObject("Kernels.so-000-gfx942.hsaco.real");
    {
        SolutionAdapter adapter(api(true));
        adapter.setLazyLoadingContext("gfx942", dir.string());
        ASSERT_EQ(adapter.loadCodeObjectFile(path("first.co")), hipSuccess);
        scribble();

        modules.failNextDataLoad = hipErrorLaunchFailure;
        EXPECT_EQ(adapter.loadCodeObjectFile(path("second.co")), hipSuccess);
        EXPECT_EQ(modules.imagesIntactAtUnload, 1u)
            << "recovery released an image before unloading its module";
        EXPECT_EQ(modules.live.size(), 2u) << "expected the helper and the retried module";
        scribble();
    }
    // first.co, then the failed attempt, the helper, and the retry.
    EXPECT_EQ(modules.dataLoads, 4u);
    EXPECT_EQ(modules.imagesIntactAtUnload, 3u);
}

// An allocation can fail after hipModuleLoadData has succeeded, while the
// adapter records the module and its image. The module must still be
// unloaded, and the image kept until it is. Repeating with up to 20 modules
// already loaded makes the image map's insertion grow its hash table.
constexpr int kMaxPreloaded = 20;

TEST_F(SolutionAdapterModuleLoad, AllocationFailureWhileRecordingALoad)
{
    writeCodeObject("library.co.real");
    for(int preloaded = 0; preloaded <= kMaxPreloaded && !HasFailure(); ++preloaded)
    {
        SCOPED_TRACE("modules already loaded: " + std::to_string(preloaded));
        sweepAllocationFailures(
            [&](SolutionAdapter& adapter) {
                for(int i = 0; i < preloaded; ++i)
                    ASSERT_EQ(adapter.loadCodeObjectFile(path("library.co")), hipSuccess);
            },
            [&](SolutionAdapter& adapter) { adapter.loadCodeObjectFile(path("library.co")); });
    }
}

TEST_F(SolutionAdapterModuleLoad, AllocationFailureWhileRecordingARotationCopy)
{
    writeCodeObject("library.co.real");
    for(int preloaded = 0; preloaded <= kMaxPreloaded && !HasFailure(); ++preloaded)
    {
        SCOPED_TRACE("modules already loaded: " + std::to_string(preloaded));
        sweepAllocationFailures(
            [&](SolutionAdapter& adapter) {
                for(int i = 0; i < preloaded; ++i)
                    ASSERT_EQ(adapter.loadCodeObjectFile(path("library.co")), hipSuccess);
            },
            [&](SolutionAdapter& adapter) {
                adapter.loadCodeObjectFileExtraCopies(path("library.co"), 1);
            });
    }
}

// Automatic code object rotation (setCodeObjectRotation): every code object file
// loaded afterwards is loaded again once per extra copy.

TEST_F(SolutionAdapterModuleLoad, AutomaticRotationRejectsANegativeCountAndALateCall)
{
    auto const file = writeCodeObject("library.co");
    SolutionAdapter adapter(api(false));

    EXPECT_EQ(adapter.setCodeObjectRotation(-1), hipErrorInvalidValue);
    EXPECT_EQ(adapter.codeObjectRotation(), 0);

    ASSERT_EQ(adapter.loadCodeObjectFile(file), hipSuccess);
    EXPECT_EQ(adapter.setCodeObjectRotation(2), hipErrorNotSupported)
        << "the code object loaded before the call would have no copies";
    EXPECT_EQ(adapter.codeObjectRotation(), 0);
    EXPECT_EQ(adapter.numRotationModules(), 1);
    EXPECT_EQ(modules.pathLoads, 1u);
}

TEST_F(SolutionAdapterModuleLoad, AutomaticRotationLoadsCopiesOfEveryCodeObjectFile)
{
    auto const first  = writeCodeObject("first.co");
    auto const second = writeCodeObject("second.co");
    {
        SolutionAdapter adapter(api(false));
        ASSERT_EQ(adapter.setCodeObjectRotation(3), hipSuccess);
        EXPECT_EQ(adapter.codeObjectRotation(), 3);

        ASSERT_EQ(adapter.loadCodeObjectFile(first), hipSuccess);
        ASSERT_EQ(adapter.loadCodeObjectFile(second), hipSuccess);
        EXPECT_EQ(adapter.numRotationModules(), 4);
        EXPECT_EQ(modules.live.size(), 8u)
            << "each file and each of its three copies must be a separate module";
        EXPECT_EQ(adapter.codeObjectRotation(), 3);
    }
    EXPECT_EQ(modules.pathLoads, 8u);
}

TEST_F(SolutionAdapterModuleLoad, AutomaticRotationCopiesKeepTheirImages)
{
    writeCodeObject("library.co.real");
    {
        SolutionAdapter adapter(api(true));
        ASSERT_EQ(adapter.setCodeObjectRotation(2), hipSuccess);
        ASSERT_EQ(adapter.loadCodeObjectFile(path("library.co")), hipSuccess);
        scribble();
    }
    EXPECT_EQ(modules.dataLoads, 3u);
    EXPECT_EQ(modules.imagesIntactAtUnload, 3u)
        << "an image was released before its module was unloaded";
}

TEST_F(SolutionAdapterModuleLoad, AFailedRotationCopyTurnsAutomaticRotationOff)
{
    auto const first  = writeCodeObject("first.co");
    auto const second = writeCodeObject("second.co");
    {
        SolutionAdapter adapter(api(false));
        ASSERT_EQ(adapter.setCodeObjectRotation(3), hipSuccess);

        // The original and its first copy load; the second copy fails.
        modules.pathLoadsBeforeFailure = 2;
        EXPECT_EQ(adapter.loadCodeObjectFile(first), hipSuccess)
            << "the original module was loaded, so the load must succeed";
        EXPECT_EQ(adapter.codeObjectRotation(), 0);
        EXPECT_EQ(fakeGetLastError(), hipSuccess)
            << "the failed copy load was left pending for the caller";

        ASSERT_EQ(adapter.loadCodeObjectFile(second), hipSuccess);
    }
    // first.co, its first copy, the failed second copy, then second.co alone.
    EXPECT_EQ(modules.pathLoads, 4u);
}

// After an allocation fails at any point of loading a file and its copies, the
// adapter must still find a kernel from every copy slot, as a later launch does:
// the copy slots and the per-copy kernel caches are indexed together.
TEST_F(SolutionAdapterModuleLoad, AllocationFailureWhileLoadingAutomaticRotationCopies)
{
    writeCodeObject("library.co.real");
    sweepAllocationFailures(
        [&](SolutionAdapter& adapter) { ASSERT_EQ(adapter.setCodeObjectRotation(2), hipSuccess); },
        [&](SolutionAdapter& adapter) {
            static_cast<void>(adapter.loadCodeObjectFile(path("library.co")));
        },
        [&](SolutionAdapter& adapter) {
            int const copies = adapter.numRotationModules();
            for(int copy = 0; copy < copies; ++copy)
            {
                adapter.selectRotationCopy(copy);
                static_cast<void>(adapter.initKernel("kernel"));
            }
            adapter.selectRotationCopy(0);
        });
}

// An out-of-memory reload on another thread can empty the copy slots while a
// copy is loading without the adapter's lock. Here it runs inside the second
// copy's load. The copy must then not be recorded (it is unloaded instead), and
// rotation is off.
TEST_F(SolutionAdapterModuleLoad, ReloadWhileARotationCopyLoadsDropsTheCopy)
{
    auto const first = writeCodeObject("first.co");
    auto const second = writeCodeObject("second.co");
    writeCodeObject("Kernels.so-000-gfx942.hsaco");
    {
        SolutionAdapter adapter(api(false));
        adapter.setLazyLoadingContext("gfx942", dir.string());
        ASSERT_EQ(adapter.setCodeObjectRotation(2), hipSuccess);

        // Path loads: first.co, its copy 1, then its copy 2, which runs the reload.
        modules.hookAtPathLoad = 3;
        modules.pathLoadHook   = [&] {
            modules.failNextPathLoad = hipErrorLaunchFailure;
            EXPECT_EQ(adapter.loadCodeObjectFile(second), hipSuccess)
                << "the reload and retry of second.co failed";
        };
        EXPECT_EQ(adapter.loadCodeObjectFile(first), hipSuccess);
        EXPECT_TRUE(modules.pathLoadHook == nullptr) << "the reload never ran";
        EXPECT_EQ(adapter.codeObjectRotation(), 0);
        EXPECT_EQ(adapter.numRotationModules(), 1) << "a copy was recorded after the reload";
        // The helper and the retried second.co; first.co, its copy 1 and the
        // dropped copy 2 are unloaded.
        EXPECT_EQ(modules.live.size(), 2u);
    }
}

// The helper bundle loads first, so a lookup that went through the modules in
// load order would fail there first, and the failure would replace an error the
// caller had pending. Every copy looks in the kernel's own code object first.
TEST_F(SolutionAdapterModuleLoad, ACopyLooksAKernelUpInItsOwnCodeObjectFirst)
{
    auto const helper                   = writeCodeObject("Kernels.so-000-gfx942.hsaco");
    auto const gemm                     = writeCodeObject("gemm.co");
    modules.kernelFile["gemm_kernel"]   = "gemm.co";
    modules.kernelFile["helper_kernel"] = "Kernels.so-000-gfx942.hsaco";
    {
        SolutionAdapter adapter(api(false));
        ASSERT_EQ(adapter.setCodeObjectRotation(2), hipSuccess);
        ASSERT_EQ(adapter.loadCodeObjectFile(helper), hipSuccess);
        ASSERT_EQ(adapter.loadCodeObjectFile(gemm), hipSuccess);
        ASSERT_EQ(adapter.numRotationModules(), 3);

        for(int copy = 0; copy < 3; ++copy)
        {
            SCOPED_TRACE("copy " + std::to_string(copy));
            adapter.selectRotationCopy(copy);
            modules.lastError = hipErrorInvalidValue; // the caller's
            EXPECT_EQ(adapter.initKernel("gemm_kernel", "gemm.co", false), hipSuccess);
            // A helper kernel's invocation names the solution's code object.
            EXPECT_EQ(adapter.initKernel("helper_kernel", "gemm.co", true), hipSuccess);
            EXPECT_EQ(modules.failedLookups, 0u);
            EXPECT_EQ(fakeGetLastError(), hipErrorInvalidValue)
                << "the lookup discarded the error the caller left pending";
        }
    }
}

// A copy that lacks the kernel's code object, because loading its copy failed,
// resolves the kernel from the original module, again without a failed lookup.
TEST_F(SolutionAdapterModuleLoad, ACopyWithoutTheKernelsCodeObjectUsesTheOriginal)
{
    auto const helper                 = writeCodeObject("Kernels.so-000-gfx942.hsaco");
    auto const gemm                   = writeCodeObject("gemm.co");
    modules.kernelFile["gemm_kernel"] = "gemm.co";
    {
        SolutionAdapter adapter(api(false));
        ASSERT_EQ(adapter.setCodeObjectRotation(1), hipSuccess);
        ASSERT_EQ(adapter.loadCodeObjectFile(helper), hipSuccess);
        // gemm.co loads; its copy fails.
        modules.pathLoadsBeforeFailure = 1;
        ASSERT_EQ(adapter.loadCodeObjectFile(gemm), hipSuccess);
        ASSERT_EQ(adapter.codeObjectRotation(), 0);
        ASSERT_EQ(adapter.numRotationModules(), 2) << "the helper's copy stays loaded";

        adapter.selectRotationCopy(1);
        modules.lastError = hipErrorInvalidValue; // the caller's
        EXPECT_EQ(adapter.initKernel("gemm_kernel", "gemm.co", false), hipSuccess);
        EXPECT_EQ(modules.failedLookups, 0u);
        EXPECT_EQ(fakeGetLastError(), hipErrorInvalidValue)
            << "the lookup discarded the error the caller left pending";
    }
}

// Copies take device memory the originals may need. A code object load that runs
// out of it while copies are loaded frees them all and loads the file again.
TEST_F(SolutionAdapterModuleLoad, RunningOutOfMemoryWithCopiesLoadedFreesThem)
{
    auto const first  = writeCodeObject("first.co");
    auto const second = writeCodeObject("second.co");
    writeCodeObject("Kernels.so-000-gfx942.hsaco");
    {
        SolutionAdapter adapter(api(false));
        adapter.setLazyLoadingContext("gfx942", dir.string());
        ASSERT_EQ(adapter.setCodeObjectRotation(2), hipSuccess);
        ASSERT_EQ(adapter.loadCodeObjectFile(first), hipSuccess);
        ASSERT_EQ(modules.live.size(), 3u);

        modules.failNextPathLoad = hipErrorOutOfMemory;
        EXPECT_EQ(adapter.loadCodeObjectFile(second), hipSuccess)
            << "the load was not retried after the copies were freed";
        EXPECT_EQ(adapter.codeObjectRotation(), 0);
        EXPECT_EQ(adapter.numRotationModules(), 1);
        // The helper the reload loads, and second.co; no copies.
        EXPECT_EQ(modules.live.size(), 2u);
    }
}

// Without copies, nothing frees memory, so running out of it is returned as before.
TEST_F(SolutionAdapterModuleLoad, RunningOutOfMemoryWithoutCopiesIsReturned)
{
    auto const first  = writeCodeObject("first.co");
    auto const second = writeCodeObject("second.co");
    writeCodeObject("Kernels.so-000-gfx942.hsaco");
    {
        SolutionAdapter adapter(api(false));
        adapter.setLazyLoadingContext("gfx942", dir.string());
        ASSERT_EQ(adapter.loadCodeObjectFile(first), hipSuccess);

        modules.failNextPathLoad = hipErrorOutOfMemory;
        EXPECT_EQ(adapter.loadCodeObjectFile(second), hipErrorOutOfMemory);
        EXPECT_EQ(modules.live.size(), 1u) << "first.co was unloaded";
    }
}

#ifdef TENSILELITE_ENABLE_LOCAL_KERNELS
TEST_F(SolutionAdapterModuleLoad, AllocationFailureWhileRecordingALocalCodeObject)
{
    writeCodeObject("local.co.real");
    for(int i = 0; i < kMaxPreloaded; ++i)
        writeCodeObject("preloaded" + std::to_string(i) + ".co.real");
    for(int preloaded = 0; preloaded <= kMaxPreloaded && !HasFailure(); ++preloaded)
    {
        SCOPED_TRACE("modules already loaded: " + std::to_string(preloaded));
        sweepAllocationFailures(
            [&](SolutionAdapter& adapter) {
                for(int i = 0; i < preloaded; ++i)
                    ASSERT_EQ(
                        adapter.loadLocalCodeObject(path("preloaded" + std::to_string(i) + ".co")),
                        hipSuccess);
            },
            [&](SolutionAdapter& adapter) { adapter.loadLocalCodeObject(path("local.co")); });
    }
}

TEST_F(SolutionAdapterModuleLoad, LocalCodeObjectKeepsItsImage)
{
    writeCodeObject("local.co.real");
    {
        SolutionAdapter adapter(api(true));
        EXPECT_EQ(adapter.loadLocalCodeObject(path("local.co")), hipSuccess);
        scribble();
    }
    EXPECT_EQ(modules.dataLoads, 1u);
    EXPECT_EQ(modules.imagesIntactAtUnload, 1u)
        << "the image passed to hipModuleLoadData was released before its module";
}
#endif
