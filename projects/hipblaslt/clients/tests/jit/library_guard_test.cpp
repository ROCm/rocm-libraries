// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Guards that stay inside one git revision: a bad library root is refused,
// and an entry whose semantic-name hash or required argument name no longer
// matches is not returned.
#include "hipblaslt-jit-component.hpp"
#include "library_fixture.hpp"
#include "solution_entry.hpp"
#include <Tensile/CachingLibrary.hpp>
#include <Tensile/ExactLogicLibrary.hpp>
#include <Tensile/SingleSolutionLibrary.hpp>
#include <Tensile/Tensile.hpp>
#include <Tensile/hip/HipHardware.hpp>
#include <Tensile/msgpack/Writing.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <fstream>
#include <functional>
#include <iterator>
#include <set>
#include <string>
#ifndef _WIN32
#include <sys/stat.h>
#endif

namespace
{
    namespace fs = std::filesystem;
    namespace hj = hipblaslt_jit;

    using Gemm     = TensileLite::ContractionProblemGemm;
    using Solution = TensileLite::ContractionSolution;

    struct Published
    {
        hj::DeviceTarget target;
        hj::CacheKey     key;
        Gemm             problem;
        int32_t          index = 0;
    };

    void publishPlain(hj::JitLibrary& library, const fs::path& scratch, Published& published)
    {
        published.target    = hipblaslt_jit_test::currentDeviceTarget();
        const auto prepared = hipblaslt_jit_test::prepareSolutions(
            fs::u8path(HIPBLASLT_JIT_DATA), published.target, scratch);
        const auto& plain = prepared.front();
        JIT_REQUIRE("The committed bundle is not the plain kernel", plain.name == "plain");

        hj::BackendInfo backend;
        backend.id        = "pregenerated";
        backend.version   = 1;
        published.key     = hj::CacheKey::make(published.target, backend, hj::jitCodeObjectVersion);
        published.problem = hipblaslt_jit_test::fp16Gemm(false, plain.ks.front());

        hj::Artifact executable;
        auto         built
            = hj::makeComgrBuilder()->build(plain.source, hj::BuildKind::Executable, executable);
        hj::keepBuildLog(built, scratch);
        JIT_REQUIRE("The build for " + published.target.targetId() + " failed: " + built.message,
                    built.ok());
        const auto solutions = hj::supportingSolutions(plain.source.solutions,
                                                       published.problem,
                                                       *published.target.hardware,
                                                       hipblaslt_jit_test::workspaceLimit);
        std::vector<int32_t> indices;
        const auto           status = library.publish(published.key,
                                            published.target.device,
                                            published.problem,
                                            executable,
                                            solutions,
                                            indices);
        JIT_REQUIRE("publish: " + status.message,
                    status.ok() && indices.size() == 1
                        && TensileLite::isJitKernelIndex(indices.front()));
        published.index = indices.front();
    }

    // create_directories honors the umask, so under 0002 a library root comes out
    // group-writable and JitLibrary refuses it. Make the root private, as the
    // library requires.
    void makePrivate(const fs::path& root)
    {
#ifndef _WIN32
        JIT_REQUIRE("Cannot make the library root private", ::chmod(root.c_str(), 0700) == 0);
#else
        (void)root;
#endif
    }

    std::vector<int32_t> lookupIndices(hj::JitLibrary& library, const Published& published)
    {
        std::vector<int32_t> indices;
        const auto           status = library.lookup(published.key,
                                           published.target.device,
                                           published.problem,
                                           *published.target.hardware,
                                           4,
                                           {},
                                           indices);
        JIT_REQUIRE("lookup: " + status.message, status.ok());
        return indices;
    }

    std::vector<fs::path> entryFiles(const fs::path& root, const std::string& extension)
    {
        std::vector<fs::path> files;
        std::error_code       error;
        for(fs::recursive_directory_iterator next(root, error), end; !error && next != end;
            next.increment(error))
        {
            if(!next->is_regular_file() || next->path().extension() != extension)
                continue;
            const auto name = next->path().filename().string();
            if(extension == ".dat"
               && (name.rfind("TensileLibrary_lazy", 0) == 0 || name.find("Mapping") != std::string::npos
                   || name == "allocator.dat"))
                continue;
            if(extension == ".dat" && next->path().generic_string().find("/k/") == std::string::npos)
                continue;
            files.push_back(next->path());
        }
        return files;
    }

    void mutateEntries(const fs::path&                                               root,
                       const std::function<void(TensileLite::ContractionSolution&)>& mutate)
    {
        using Rows    = TensileLite::ProblemSelectionLibrary<Gemm, Solution>;
        using Single  = TensileLite::SingleSolutionLibrary<Gemm, Solution>;
        using Caching = TensileLite::CachingLibrary<Gemm, Solution>;
        const auto files = entryFiles(root, ".dat");
        JIT_REQUIRE("The published library has no solution entry", !files.empty());
        for(const auto& file : files)
        {
            std::shared_ptr<TensileLite::SolutionLibrary<Gemm, Solution>> loaded;
            try
            {
                loaded = TensileLite::LoadLibraryFile<Gemm>(file.string());
            }
            catch(const std::exception& error)
            {
                JIT_REQUIRE(std::string("Cannot load ") + file.string() + ": " + error.what(),
                            false);
            }
            auto master = std::dynamic_pointer_cast<hj::GemmMaster>(loaded);
            JIT_REQUIRE("The entry is not a solution library: " + file.string(), master != nullptr);
            std::set<Solution*> seen;
            auto                once = [&](const std::shared_ptr<Solution>& solution) {
                if(!solution || !seen.insert(solution.get()).second)
                    return;
                mutate(*solution);
            };
            for(auto& item : master->solutions)
                once(item.second);
            auto library = master->library;
            if(auto cache = std::dynamic_pointer_cast<Caching>(library))
                library = cache->library();
            if(auto rows = std::dynamic_pointer_cast<Rows>(library))
                for(auto& row : rows->rows)
                    if(auto single = std::dynamic_pointer_cast<Single>(row.second))
                        once(single->solution);
            JIT_REQUIRE("The entry has no solution to edit: " + file.string(), !seen.empty());
            const auto    bytes = TensileLite::MessagePackWriteLibraryData(*master);
            std::ofstream out(file, std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(bytes.data()),
                      static_cast<std::streamsize>(bytes.size()));
            JIT_REQUIRE("Cannot rewrite " + file.string(), static_cast<bool>(out));
        }
    }

    // A root check fails before any device is used.
    void requireDisabled(const fs::path& root, const std::string& reason)
    {
        hj::JitLibrary                 library(root);
        TensileLite::hip::HipAMDGPU    hardware;
        const auto                     problem = hipblaslt_jit_test::fp16Gemm(false, 16);
        hj::CacheKey                   key;
        std::vector<int32_t>           indices;
        const auto                     status
            = library.lookup(key, 0, problem, hardware, 1, {}, indices);
        JIT_REQUIRE("lookup did not fail: " + status.message,
                    !status.ok() && indices.empty()
                        && status.message.find("JIT solution library disabled:") != std::string::npos
                        && status.message.find(reason) != std::string::npos);
    }
}

TEST_CASE("a symlinked library root is disabled", "[jit-cpu]")
{
    const auto base = fs::u8path(HIPBLASLT_JIT_LAUNCH_SCRATCH) / "root-symlink";
    fs::remove_all(base);
    const auto real = base / "real";
    fs::create_directories(real);
    const auto link = base / "link";
    fs::create_directory_symlink(real, link);
    requireDisabled(link, "is a symbolic link");
}

TEST_CASE("a library root that is not a directory is disabled", "[jit-cpu]")
{
    const auto base = fs::u8path(HIPBLASLT_JIT_LAUNCH_SCRATCH) / "root-file";
    fs::remove_all(base);
    fs::create_directories(base.parent_path());
    {
        std::ofstream out(base);
        out << "not a directory\n";
        JIT_REQUIRE("Cannot create the file used as a library root", static_cast<bool>(out));
    }
    requireDisabled(base, "is not a directory");
}

#ifndef _WIN32
TEST_CASE("a group-writable library root is disabled", "[jit-cpu]")
{
    const auto root = fs::u8path(HIPBLASLT_JIT_LAUNCH_SCRATCH) / "root-group-writable";
    fs::remove_all(root);
    fs::create_directories(root);
    JIT_REQUIRE("Cannot make the library root group-writable", ::chmod(root.c_str(), 0770) == 0);
    requireDisabled(root, "is writable by group or others");
}
#endif

TEST_CASE("a rewritten content hash is not reused in this revision", "[jit-gpu]")
{
    const auto base = fs::u8path(HIPBLASLT_JIT_LAUNCH_SCRATCH) / "entry-hash";
    fs::remove_all(base);
    // JitLibrary creates root with mode 0700. A root created here would take
    // the umask, and a group-writable root is disabled.
    const auto root    = base / "library";
    const auto scratch = base / "scratch";
    fs::create_directories(scratch);
    makePrivate(root);

    Published published;
    {
        hj::JitLibrary library(root);
        publishPlain(library, scratch, published);
    }
    hj::JitLibrary library(root);
    const auto     revision = library.buildDirectory();
    const auto     files    = entryFiles(revision, ".hash");
    JIT_REQUIRE("This revision has no semantic-name hash", files.size() == 1);
    {
        std::ofstream out(files.front(), std::ios::binary | std::ios::trunc);
        out << published.index << " 0000000000000000\n";
        JIT_REQUIRE("Cannot rewrite the content hash", static_cast<bool>(out));
    }
    hj::JitLibrary fresh(root);
    const auto     rejected = lookupIndices(fresh, published);
    JIT_REQUIRE("lookup returned an entry whose content hash does not match", rejected.empty());
}

TEST_CASE("an entry that lost AddressD is not reused in this revision", "[jit-gpu]")
{
    const auto base = fs::u8path(HIPBLASLT_JIT_LAUNCH_SCRATCH) / "entry-address-d";
    fs::remove_all(base);
    // JitLibrary creates root with mode 0700. A root created here would take
    // the umask, and a group-writable root is disabled.
    const auto root    = base / "library";
    const auto scratch = base / "scratch";
    fs::create_directories(scratch);
    makePrivate(root);

    Published published;
    {
        hj::JitLibrary library(root);
        publishPlain(library, scratch, published);
    }
    const auto revision = hj::JitLibrary(root).buildDirectory();
    const auto objects  = entryFiles(revision, ".co");
    JIT_REQUIRE("This revision has no code object", objects.size() == 1);
    {
        std::ifstream input(objects.front(), std::ios::binary);
        const std::string text{std::istreambuf_iterator<char>(input), {}};
        JIT_REQUIRE("The code object does not declare AddressD",
                    text.find("AddressD") != std::string::npos);
    }
    mutateEntries(revision, [](Solution& solution) {
        auto&      args     = solution.customKernel.args;
        const auto addressD = std::find_if(args.begin(), args.end(), [](const auto& arg) {
            return arg.semantic == TensileLite::CustomArgSemantic::AddressD;
        });
        JIT_REQUIRE("The stored record has no AddressD semantic", addressD != args.end());
        args.erase(addressD);
    });

    hj::JitLibrary fresh(root);
    const auto     rejected = lookupIndices(fresh, published);
    JIT_REQUIRE("lookup returned an entry after AddressD was removed", rejected.empty());
}
