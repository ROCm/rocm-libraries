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
#include <Tensile/msgpack/MessagePack.hpp>
#include <Tensile/msgpack/Writing.hpp>
#include <catch2/catch_test_macros.hpp>
#include <msgpack.hpp>

#include <algorithm>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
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

    msgpack::object* mapValue(msgpack::object& map, const std::string& key)
    {
        if(map.type != msgpack::type::MAP)
            return nullptr;
        for(uint32_t i = 0; i < map.via.map.size; ++i)
        {
            auto& pair = map.via.map.ptr[i];
            if(pair.key.type == msgpack::type::STR && pair.key.as<std::string>() == key)
                return &pair.val;
        }
        return nullptr;
    }

    // A solution's descriptor is fixed once the solution exists, so rebuild the
    // record from its own bytes with one declared argument dropped.
    std::shared_ptr<Solution> withoutArgument(const Solution& solution, const std::string& semantic)
    {
        const auto bytes    = TensileLite::MessagePackWriteSolutionData(solution);
        auto       document = msgpack::unpack(reinterpret_cast<const char*>(bytes.data()),
                                        bytes.size());
        msgpack::object record = document.get();
        auto* const    kernel  = mapValue(record, "customKernel");
        auto* const    args    = kernel ? mapValue(*kernel, "args") : nullptr;
        JIT_REQUIRE("The stored record has no custom kernel arguments",
                    args != nullptr && args->type == msgpack::type::ARRAY);
        auto&    array = args->via.array;
        uint32_t kept  = 0;
        bool     found = false;
        for(uint32_t i = 0; i < array.size; ++i)
        {
            auto* const name = mapValue(array.ptr[i], "semantic");
            if(!found && name != nullptr && name->type == msgpack::type::STR
               && name->as<std::string>() == semantic)
            {
                found = true;
                continue;
            }
            array.ptr[kept++] = array.ptr[i];
        }
        array.size = kept;
        JIT_REQUIRE("The stored record has no " + semantic + " semantic", found);

        TensileLite::Serialization::MessagePackInput reader(record);
        std::shared_ptr<Solution>                    rebuilt;
        reader.input(rebuilt);
        JIT_REQUIRE("The edited record does not load", reader.error.empty() && rebuilt != nullptr);
        return rebuilt;
    }

    // Replaces every solution in each published entry with what `rebuild` returns.
    void rewriteEntries(
        const fs::path&                                                            root,
        const std::function<std::shared_ptr<Solution>(const Solution&)>& rebuild)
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
            std::map<Solution*, std::shared_ptr<Solution>> rebuilt;
            auto once = [&](std::shared_ptr<Solution>& solution) {
                if(!solution)
                    return;
                auto [entry, inserted] = rebuilt.try_emplace(solution.get());
                if(inserted)
                    entry->second = rebuild(*solution);
                solution = entry->second;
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
            JIT_REQUIRE("The entry has no solution to edit: " + file.string(), !rebuilt.empty());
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
    rewriteEntries(revision, [](const Solution& solution) {
        return withoutArgument(solution, "AddressD");
    });

    hj::JitLibrary fresh(root);
    const auto     rejected = lookupIndices(fresh, published);
    JIT_REQUIRE("lookup returned an entry after AddressD was removed", rejected.empty());
}
