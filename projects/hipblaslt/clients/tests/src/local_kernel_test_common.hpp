// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
//
// Shared helpers for the local kernel registration tests.
//
// Registered kernels are process-global, so each test runs its DISABLED_ worker
// in a child process. This keeps them from leaking into other tests and lets
// the worker assert it starts with nothing registered.

#pragma once

#include <gtest/gtest.h>

#include <hip/hip_runtime.h>
#include <hip/hiprtc.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <hipblaslt/hipblaslt-local-kernel.h>
#include <hipblaslt/hipblaslt.h>

#ifdef TENSILE_MSGPACK
#include <Tensile/ContractionProblem.hpp>
#include <Tensile/ContractionSolution.hpp>
#include <Tensile/MasterSolutionLibrary.hpp>
#include <Tensile/Tensile.hpp>
#include <Tensile/msgpack/Writing.hpp>
#endif

#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

extern char** environ;

namespace local_kernel_test
{
    // Small M with large N and K.
    inline constexpr int64_t M = 16, N = 6144, K = 2048;

    inline constexpr uint64_t MAX_WORKSPACE = 64ull * 1024 * 1024;

    // Matches TensileLite::LocalKernelIndexBase.
    inline constexpr int LOCAL_INDEX_BASE = 3 << 29;

    // bf16 1.0. With A and B all ones, every element of D is exactly K.
    inline constexpr uint16_t BF16_ONE = 0x3F80;

    // Solution index carried at the head of an algo's opaque data.
    inline int algoIndex(hipblasLtMatmulAlgo_t const& algo)
    {
        int index = -1;
        std::memcpy(&index, algo.data, sizeof(index));
        return index;
    }

    inline std::string selfExe()
    {
        std::error_code ec;
        auto            path = std::filesystem::read_symlink("/proc/self/exe", ec);
        return ec ? std::string{} : path.string();
    }

    // PCI device id of the current GPU, e.g. "75a0", or empty if unreadable.
    inline std::string devicePciId()
    {
        int device = 0;
        if(hipGetDevice(&device) != hipSuccess)
            return {};

        char bus[64] = {};
        if(hipDeviceGetPCIBusId(bus, sizeof(bus), device) != hipSuccess)
            return {};

        std::string lower(bus);
        std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);

        std::ifstream in("/sys/bus/pci/devices/" + lower + "/device");
        std::string   id;
        if(!in || !(in >> id))
            return {};
        if(id.rfind("0x", 0) == 0)
            id = id.substr(2);
        return id;
    }

    // Compute unit count of the current GPU as the library's hardware
    // predicates see it, or 0 if unreadable.
    inline int deviceCuCount()
    {
        int device = 0, count = 0;
        if(hipGetDevice(&device) != hipSuccess
           || hipDeviceGetAttribute(&count, hipDeviceAttributePhysicalMultiProcessorCount, device)
                  != hipSuccess)
            return 0;
        return count;
    }

    // Whether a shard serves the GPU with this PCI device id and compute unit
    // count. Shards built for one compute unit count carry "_CU<count>", and
    // shards of an architecture split by chip (gfx942, gfx950) "_ID<id>[-<id>...]";
    // a shard without them serves every GPU of its architecture.
    inline bool shardServesDevice(std::string const& name, std::string const& pciId, int cuCount)
    {
        auto const cuAt = name.rfind("_CU");
        if(cuCount > 0 && cuAt != std::string::npos)
        {
            auto end = cuAt + 3;
            while(end < name.size() && std::isdigit(static_cast<unsigned char>(name[end])))
                ++end;
            if(end > cuAt + 3 && (end == name.size() || name[end] == '_')
               && std::stoi(name.substr(cuAt + 3, end - cuAt - 3)) != cuCount)
                return false;
        }

        auto const idAt = name.rfind("_ID");
        if(pciId.empty() || idAt == std::string::npos)
            return true;
        auto const  end = name.find('_', idAt + 1);
        std::string ids = name.substr(idAt + 3, end == std::string::npos ? end : end - idAt - 3);
        std::transform(ids.begin(), ids.end(), ids.begin(), ::tolower);
        return ("-" + ids + "-").find("-" + pciId + "-") != std::string::npos;
    }

    // Directories that may hold compiled kernel shards, relative to the
    // executable so the test works from the build tree or an install.
    inline std::vector<std::string> libraryRoots()
    {
        std::vector<std::string> roots;
        if(char const* env = std::getenv("HIPBLASLT_LOCAL_KERNEL_TEST_LIB_DIR"))
            roots.emplace_back(env);

        static char const* const relative[] = {
            "Tensile/library", // build tree
            "lib/hipblaslt/library", // install tree
            "hipblaslt-install/lib/hipblaslt/library", // in-repo install
        };

        std::error_code ec;
        for(std::filesystem::path dir = std::filesystem::path(selfExe()).parent_path();
            !dir.empty() && dir != dir.root_path();
            dir = dir.parent_path())
        {
            for(auto const* suffix : relative)
            {
                auto candidate = dir / suffix;
                if(std::filesystem::is_directory(candidate, ec))
                    roots.push_back(candidate.string());
            }
        }
        return roots;
    }

    // Candidate bf16 TN payloads for this GPU, largest first since larger
    // shards are more likely to hold a usable kernel.
    inline std::vector<std::string> candidatePayloads()
    {
        const std::string pciId   = devicePciId();
        const int         cuCount = deviceCuCount();

        std::vector<std::pair<uintmax_t, std::string>> found;
        std::error_code                                ec;

        for(auto const& root : libraryRoots())
        {
            for(auto const& arch : std::filesystem::directory_iterator(root, ec))
            {
                if(!arch.is_directory())
                    continue;
                for(auto const& entry : std::filesystem::directory_iterator(arch.path(), ec))
                {
                    std::string name = entry.path().filename().string();
                    if(name.rfind("TensileLibrary_BB_BB_", 0) != 0)
                        continue;
                    if(name.find("_Alik_Bljk_") == std::string::npos)
                        continue;

                    if(!shardServesDevice(name, pciId, cuCount))
                        continue;

                    // Pass the bare ".dat" name; the loader finds ".dat.zlib".
                    std::string stem = entry.path().string();
                    for(std::string suffix : {std::string(".zlib"), std::string(".dat")})
                        if(stem.size() > suffix.size()
                           && stem.compare(stem.size() - suffix.size(), suffix.size(), suffix) == 0)
                            stem.resize(stem.size() - suffix.size());
                    if(stem == entry.path().string())
                        continue; // not a .dat/.dat.zlib
                    if(!std::filesystem::exists(stem + ".co"))
                        continue;

                    found.emplace_back(entry.file_size(ec), stem);
                }
            }
            if(!found.empty())
                break;
        }

        std::sort(found.begin(), found.end(), [](auto const& a, auto const& b) {
            return a.first > b.first;
        });
        std::vector<std::string> stems;
        for(auto const& f : found)
            if(std::find(stems.begin(), stems.end(), f.second) == stems.end())
                stems.push_back(f.second);
        return stems;
    }

    struct Problem
    {
        int64_t                     m    = M;
        hipblasLtMatmulDesc_t       desc = nullptr;
        hipblasLtMatrixLayout_t     la = nullptr, lb = nullptr, lc = nullptr, ld = nullptr;
        hipblasLtMatmulPreference_t pref = nullptr;
    };

    // A bf16 TN GEMM at m x N x K, no epilogue.
    inline hipblasStatus_t buildProblem(Problem& p, int64_t m = M)
    {
        p.m     = m;
        auto st = hipblasLtMatmulDescCreate(&p.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F);
        if(st != HIPBLAS_STATUS_SUCCESS)
            return st;

        hipblasOperation_t opT = HIPBLAS_OP_T, opN = HIPBLAS_OP_N;
        if((st = hipblasLtMatmulDescSetAttribute(
                p.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)))
           != HIPBLAS_STATUS_SUCCESS)
            return st;
        if((st = hipblasLtMatmulDescSetAttribute(
                p.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)))
           != HIPBLAS_STATUS_SUCCESS)
            return st;

        if((st = hipblasLtMatrixLayoutCreate(&p.la, HIP_R_16BF, K, m, K)) != HIPBLAS_STATUS_SUCCESS
           || (st = hipblasLtMatrixLayoutCreate(&p.lb, HIP_R_16BF, K, N, K))
                  != HIPBLAS_STATUS_SUCCESS
           || (st = hipblasLtMatrixLayoutCreate(&p.lc, HIP_R_16BF, m, N, m))
                  != HIPBLAS_STATUS_SUCCESS
           || (st = hipblasLtMatrixLayoutCreate(&p.ld, HIP_R_16BF, m, N, m))
                  != HIPBLAS_STATUS_SUCCESS)
            return st;

        if((st = hipblasLtMatmulPreferenceCreate(&p.pref)) != HIPBLAS_STATUS_SUCCESS)
            return st;

        uint64_t maxWs = MAX_WORKSPACE;
        return hipblasLtMatmulPreferenceSetAttribute(
            p.pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &maxWs, sizeof(maxWs));
    }

    // The heuristic's top `count` choices, best first.
    inline std::vector<hipblasLtMatmulHeuristicResult_t>
        topResults(hipblasLtHandle_t handle, Problem const& p, int count)
    {
        std::vector<hipblasLtMatmulHeuristicResult_t> results(count);
        int                                           returned = 0;
        if(hipblasLtMatmulAlgoGetHeuristic(
               handle, p.desc, p.la, p.lb, p.lc, p.ld, p.pref, count, results.data(), &returned)
           != HIPBLAS_STATUS_SUCCESS)
            return {};
        results.resize(returned);
        return results;
    }

    inline std::vector<int> topIndices(hipblasLtHandle_t handle, Problem const& p, int count)
    {
        std::vector<int> indices;
        for(auto const& result : topResults(handle, p, count))
            indices.push_back(algoIndex(result.algo));
        return indices;
    }

    inline int topIndex(hipblasLtHandle_t handle, Problem const& p)
    {
        auto indices = topIndices(handle, p, 1);
        return indices.empty() ? -1 : indices[0];
    }

    // First index that resolves and can serve the problem within the workspace
    // budget, or -1.
    inline int findUsableKernel(hipblasLtHandle_t                 handle,
                                Problem const&                    p,
                                std::vector<int> const&           indices,
                                hipblasLtMatmulHeuristicResult_t& out,
                                size_t&                           workspace)
    {
        for(int idx : indices)
        {
            std::vector<int>                              one{idx};
            std::vector<hipblasLtMatmulHeuristicResult_t> got;
            if(hipblaslt_ext::getAlgosFromIndex(handle, one, got) != HIPBLAS_STATUS_SUCCESS
               || got.empty())
                continue;

            size_t ws    = 0;
            float  alpha = 1.0f, beta = 0.0f;
            if(hipblaslt_ext::matmulIsAlgoSupported(
                   handle, p.desc, &alpha, p.la, p.lb, &beta, p.lc, p.ld, got[0].algo, ws)
               != HIPBLAS_STATUS_SUCCESS)
                continue;
            if(ws > MAX_WORKSPACE)
                continue;

            out       = got[0];
            workspace = ws;
            return idx;
        }
        return -1;
    }

    struct Registered
    {
        std::string                      stem;
        int                              index     = -1;
        size_t                           workspace = 0;
        hipblasLtMatmulHeuristicResult_t result{};
    };

    // Registers payloads from `candidates`, skipping `avoid` unless nothing
    // else works, until one holds a kernel that can serve `p`. Not every shard
    // has one for this GPU and shape.
    inline Registered registerUsable(hipblasLtHandle_t               handle,
                                     Problem const&                  p,
                                     std::vector<std::string> const& candidates,
                                     std::string const&              avoid = {})
    {
        std::vector<std::string> ordered;
        for(auto const& stem : candidates)
            if(stem != avoid)
                ordered.push_back(stem);
        if(!avoid.empty())
            ordered.push_back(avoid);

        for(auto const& stem : ordered)
        {
            const std::string dat = stem + ".dat", co = stem + ".co";

            std::vector<int> indices(4096);
            int              numIndices = 0;
            if(hipblasLtLocalKernelRegister(handle,
                                            dat.c_str(),
                                            co.c_str(),
                                            indices.data(),
                                            static_cast<int>(indices.size()),
                                            &numIndices)
               != HIPBLAS_STATUS_SUCCESS)
            {
                ADD_FAILURE() << "registration failed for " << stem;
                continue;
            }
            indices.resize(std::min<size_t>(numIndices, indices.size()));

            Registered r;
            r.stem  = stem;
            r.index = findUsableKernel(handle, p, indices, r.result, r.workspace);
            if(r.index >= 0)
                return r;
        }
        return {};
    }

    struct DeviceBuffer
    {
        void* ptr = nullptr;

        explicit DeviceBuffer(size_t bytes)
        {
            if(hipMalloc(&ptr, bytes) != hipSuccess)
                ptr = nullptr;
        }
        ~DeviceBuffer()
        {
            if(ptr)
                static_cast<void>(hipFree(ptr));
        }
        DeviceBuffer(DeviceBuffer const&)            = delete;
        DeviceBuffer& operator=(DeviceBuffer const&) = delete;
    };

    inline float bf16ToFloat(uint16_t bits)
    {
        uint32_t widened = static_cast<uint32_t>(bits) << 16;
        float    value;
        std::memcpy(&value, &widened, sizeof(value));
        return value;
    }

    inline bool allEqualK(std::vector<uint16_t> const& d)
    {
        return !d.empty() && std::all_of(d.begin(), d.end(), [](uint16_t bits) {
            return bf16ToFloat(bits) == static_cast<float>(K);
        });
    }

    // Runs `algo` on the current device with A and B all ones and D and the
    // workspace zeroed, and returns D in `hD`.
    inline void runMatmul(hipblasLtHandle_t            handle,
                          Problem const&               p,
                          hipblasLtMatmulAlgo_t const& algo,
                          size_t                       workspace,
                          std::vector<uint16_t>&       hD)
    {
        hD.clear();
        const size_t          m = static_cast<size_t>(p.m);
        std::vector<uint16_t> hA(K * m, BF16_ONE), hB(K * N, BF16_ONE);
        DeviceBuffer          dA(hA.size() * 2), dB(hB.size() * 2);
        DeviceBuffer          dC(m * N * 2), dD(m * N * 2), dWs(MAX_WORKSPACE);
        ASSERT_NE(dA.ptr, nullptr);
        ASSERT_NE(dB.ptr, nullptr);
        ASSERT_NE(dC.ptr, nullptr);
        ASSERT_NE(dD.ptr, nullptr);
        ASSERT_NE(dWs.ptr, nullptr);
        ASSERT_EQ(hipMemcpy(dA.ptr, hA.data(), hA.size() * 2, hipMemcpyHostToDevice), hipSuccess);
        ASSERT_EQ(hipMemcpy(dB.ptr, hB.data(), hB.size() * 2, hipMemcpyHostToDevice), hipSuccess);
        ASSERT_EQ(hipMemset(dC.ptr, 0, m * N * 2), hipSuccess);
        ASSERT_EQ(hipMemset(dD.ptr, 0, m * N * 2), hipSuccess);
        // A kernel that splits K leaves partial sums here for a helper kernel
        // to reduce into D. Freed memory can come back with an earlier run's
        // sums, which would make a kernel that wrote nothing look correct.
        ASSERT_EQ(hipMemset(dWs.ptr, 0, MAX_WORKSPACE), hipSuccess);

        float alpha = 1.0f, beta = 0.0f;
        ASSERT_EQ(hipblasLtMatmul(handle,
                                  p.desc,
                                  &alpha,
                                  dA.ptr,
                                  p.la,
                                  dB.ptr,
                                  p.lb,
                                  &beta,
                                  dC.ptr,
                                  p.lc,
                                  dD.ptr,
                                  p.ld,
                                  &algo,
                                  dWs.ptr,
                                  workspace,
                                  nullptr),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

        hD.assign(m * N, 0);
        ASSERT_EQ(hipMemcpy(hD.data(), dD.ptr, hD.size() * 2, hipMemcpyDeviceToHost), hipSuccess);
    }

    // Runs `algo` as runMatmul does and checks that every element of D is K.
    inline void runAndCheck(hipblasLtHandle_t            handle,
                            Problem const&               p,
                            hipblasLtMatmulAlgo_t const& algo,
                            size_t                       workspace)
    {
        std::vector<uint16_t> hD;
        runMatmul(handle, p, algo, workspace, hD);
        ASSERT_FALSE(hD.empty());
        EXPECT_TRUE(allEqualK(hD))
            << "unexpected result: D[0] = " << bf16ToFloat(hD[0]) << " expected " << K;
    }

    // The current device's architecture without target features, e.g. "gfx950".
    inline std::string deviceArch()
    {
        int             device = 0;
        hipDeviceProp_t prop;
        if(hipGetDevice(&device) != hipSuccess
           || hipGetDeviceProperties(&prop, device) != hipSuccess)
            return {};
        std::string arch = prop.gcnArchName;
        return arch.substr(0, arch.find(':'));
    }

    inline bool haveTwoMatchingDevices()
    {
        int count = 0;
        if(hipGetDeviceCount(&count) != hipSuccess || count < 2)
            return false;
        hipDeviceProp_t a, b;
        if(hipGetDeviceProperties(&a, 0) != hipSuccess
           || hipGetDeviceProperties(&b, 1) != hipSuccess)
            return false;
        return std::strcmp(a.gcnArchName, b.gcnArchName) == 0;
    }

    inline std::string otherArch()
    {
        return deviceArch() == "gfx90a" ? "gfx942" : "gfx90a";
    }

    // Compiles HIP `source` for `arch` into a code object at `path`.
    inline bool compileCodeObject(std::string const& source,
                                  std::string const& arch,
                                  std::string const& path)
    {
        hiprtcProgram program;
        if(hiprtcCreateProgram(
               &program, source.c_str(), "local_kernel_test.hip", 0, nullptr, nullptr)
           != HIPRTC_SUCCESS)
            return false;

        std::string       option    = "--gpu-architecture=" + arch;
        const char*       options[] = {option.c_str()};
        std::vector<char> code;
        size_t            size = 0;
        bool              ok   = hiprtcCompileProgram(program, 1, options) == HIPRTC_SUCCESS
                  && hiprtcGetCodeSize(program, &size) == HIPRTC_SUCCESS;
        if(ok)
        {
            code.resize(size);
            ok = hiprtcGetCode(program, code.data()) == HIPRTC_SUCCESS;
        }
        else if(hiprtcGetProgramLogSize(program, &size) == HIPRTC_SUCCESS && size > 0)
        {
            std::string log(size, '\0');
            if(hiprtcGetProgramLog(program, log.data()) == HIPRTC_SUCCESS)
                std::fprintf(stderr, "hiprtc: %s\n", log.c_str());
        }
        static_cast<void>(hiprtcDestroyProgram(&program));
        if(!ok)
            return false;

        std::ofstream out(path, std::ios::binary);
        out.write(code.data(), static_cast<std::streamsize>(code.size()));
        return static_cast<bool>(out);
    }

    // Empty kernels with these names. The parameter is larger than any
    // TensileLite kernel's arguments, so launching with those is accepted.
    inline std::string standInKernels(std::vector<std::string> const& names)
    {
        std::string source = "struct StandInArgs { unsigned char bytes[4096]; };\n";
        for(auto const& name : names)
            source += "extern \"C\" __global__ void " + name + "(StandInArgs) {}\n";
        return source;
    }

#ifdef TENSILE_MSGPACK
    // A SolutionUID drawn as SolutionIdGen draws one: milliseconds since
    // 2026-01-01 UTC above 24 low bits. One drawn now is above every UID this
    // build's library holds, since those were drawn when it was built or
    // before, so it names no shipped solution.
    inline uint64_t freshUid()
    {
        using namespace std::chrono;
        constexpr int64_t            epochMs = 1767225600000; // 2026-01-01T00:00:00Z
        static std::atomic<uint32_t> drawn{0};
        const int64_t                ms
            = duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count() - epochMs;
        return (static_cast<uint64_t>(ms) << 24) | ((static_cast<uint64_t>(getpid()) & 0xfff) << 12)
               | (drawn++ & 0xfff);
    }

    using PayloadShard
        = std::shared_ptr<TensileLite::MasterSolutionLibrary<TensileLite::ContractionProblemGemm>>;

    // The payload shard `source` with every solution parsed, or null.
    inline PayloadShard loadPayloadShard(std::string const& source)
    {
        using Problem  = TensileLite::ContractionProblemGemm;
        using Solution = TensileLite::ContractionSolution;
        auto shard     = std::dynamic_pointer_cast<TensileLite::MasterSolutionLibrary<Problem>>(
            TensileLite::LoadLibraryFile<Problem, Solution>(source));
        if(shard)
            shard->materializeAllSolutions();
        return shard;
    }

    // The shard's solutions in the order registration assigns their indices.
    inline std::vector<std::shared_ptr<TensileLite::ContractionSolution>>
        payloadSolutions(PayloadShard const& shard)
    {
        std::vector<std::shared_ptr<TensileLite::ContractionSolution>> solutions;
        if(shard)
            for(auto const& entry : shard->solutions)
                if(entry.second)
                    solutions.push_back(entry.second);
        return solutions;
    }

    // The kernel names of the payload shard's solutions, in the order
    // registration assigns their indices, as getKernelNameFromAlgo reports them.
    inline std::vector<std::string> payloadKernelNames(std::string const& source)
    {
        std::vector<std::string> names;
        for(auto const& solution : payloadSolutions(loadPayloadShard(source)))
            names.push_back(solution->kernelName);
        return names;
    }

    // Writes the payload shard `source` to `output`, an uncompressed .dat,
    // giving its solutions, in the order registration assigns their indices,
    // the SolutionUIDs in `uids`, one per solution.
    inline bool writePayloadWithUids(std::string const&           source,
                                     std::string const&           output,
                                     std::vector<uint64_t> const& uids)
    {
        auto       shard     = loadPayloadShard(source);
        auto const solutions = payloadSolutions(shard);
        if(solutions.empty() || solutions.size() != uids.size())
            return false;
        for(size_t i = 0; i < solutions.size(); ++i)
            solutions[i]->solutionUid = uids[i];

        auto const    bytes = TensileLite::MessagePackWriteLibraryData(*shard);
        std::ofstream file(output, std::ios::binary);
        file.write(reinterpret_cast<char const*>(bytes.data()),
                   static_cast<std::streamsize>(bytes.size()));
        return static_cast<bool>(file);
    }

    // writePayloadWithUids with a fresh UID for each solution. Returns the
    // UIDs, or nothing on failure.
    inline std::vector<uint64_t> writePayloadWithFreshUids(std::string const& source,
                                                           std::string const& output)
    {
        std::vector<uint64_t> uids(payloadSolutions(loadPayloadShard(source)).size());
        for(auto& uid : uids)
            uid = freshUid();
        return writePayloadWithUids(source, output, uids) ? uids : std::vector<uint64_t>{};
    }

    // The exit status of a worker that found no SolutionUID map in this build,
    // where registered kernels keep no UID.
    inline constexpr int WORKER_SKIPPED = 77;

    // Set, as the local kernels CI sets it, the build must have a UID map, so
    // a worker that finds none fails its test instead of skipping it.
    inline constexpr char REQUIRE_UID_MAP_ENV[] = "HIPBLASLT_LOCAL_KERNEL_TEST_REQUIRE_UID_MAP";

    // In a worker: ends it with WORKER_SKIPPED if this build has no UID map.
    inline void exitIfNoUidMap(hipblasLtHandle_t handle)
    {
        std::vector<hipblasLtMatmulHeuristicResult_t> found;
        if(hipblaslt_ext::getAlgosFromUid(handle, {}, found) != HIPBLAS_STATUS_NOT_SUPPORTED)
            return;
        std::printf("no SolutionUID map in this build\n");
        std::fflush(stdout);
        hipblasLtDestroy(handle);
        std::exit(WORKER_SKIPPED);
    }
#endif

// In a test that runs a worker: skips it if the worker found no UID map, or
// fails it if REQUIRE_UID_MAP_ENV is set.
#define LOCAL_KERNEL_SKIP_WITHOUT_UID_MAP(status)                                       \
    do                                                                                  \
    {                                                                                   \
        if((status) == ::local_kernel_test::WORKER_SKIPPED)                             \
        {                                                                               \
            if(std::getenv(::local_kernel_test::REQUIRE_UID_MAP_ENV))                   \
                FAIL() << "no SolutionUID map, but this build must have one";           \
            GTEST_SKIP() << "no SolutionUID map in this build";                         \
        }                                                                               \
    } while(false)

    // Copies the first half of `from` to `to`.
    inline bool writeTruncatedCopy(std::string const& from, std::string const& to)
    {
        std::ifstream     in(from, std::ios::binary);
        std::vector<char> bytes((std::istreambuf_iterator<char>(in)),
                                std::istreambuf_iterator<char>());
        if(bytes.size() < 2)
            return false;
        std::ofstream out(to, std::ios::binary);
        out.write(bytes.data(), static_cast<std::streamsize>(bytes.size() / 2));
        return static_cast<bool>(out);
    }

    // A directory for generated payload files, removed with the object.
    struct ScratchDir
    {
        std::filesystem::path path;

        ScratchDir()
            : path(std::filesystem::temp_directory_path()
                   / ("hipblaslt-local-kernel-" + std::to_string(getpid())))
        {
            std::filesystem::create_directories(path);
        }
        ~ScratchDir()
        {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
        std::string file(std::string const& name) const
        {
            return (path / name).string();
        }
    };

    inline constexpr char LIBRARY_ENV[] = "HIPBLASLT_LOCAL_KERNEL_LIBRARY";

    // Starts this executable with only the named DISABLED_ case enabled and
    // returns its pid, or -1. Uses posix_spawn because forking after HIP
    // initialization is unsafe. The child does not inherit LIBRARY_ENV; `env`
    // adds "NAME=value" entries. A non-empty `errorLog` receives its stderr.
    inline pid_t spawnWorker(std::string const&              filter,
                             std::vector<std::string> const& env      = {},
                             std::string const&              errorLog = {})
    {
        std::string exe = selfExe();
        if(exe.empty())
            return -1;

        std::string alsoDisabled = "--gtest_also_run_disabled_tests";
        std::string filterArg    = "--gtest_filter=" + filter;
        char*       argv[]       = {exe.data(), alsoDisabled.data(), filterArg.data(), nullptr};

        const std::string        prefix = std::string(LIBRARY_ENV) + "=";
        std::vector<std::string> owned(env);
        std::vector<char*>       envp;
        for(char** entry = environ; *entry; ++entry)
            if(std::strncmp(*entry, prefix.c_str(), prefix.size()) != 0)
                envp.push_back(*entry);
        for(auto& entry : owned)
            envp.push_back(entry.data());
        envp.push_back(nullptr);

        posix_spawn_file_actions_t actions;
        if(posix_spawn_file_actions_init(&actions) != 0)
            return -1;
        if(!errorLog.empty()
           && posix_spawn_file_actions_addopen(
                  &actions, STDERR_FILENO, errorLog.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644)
                  != 0)
        {
            posix_spawn_file_actions_destroy(&actions);
            return -1;
        }

        pid_t      pid = 0;
        const bool spawned
            = posix_spawn(&pid, exe.c_str(), &actions, nullptr, argv, envp.data()) == 0;
        posix_spawn_file_actions_destroy(&actions);
        return spawned ? pid : -1;
    }

    // Exit status of a spawned worker, or -1.
    inline int waitWorker(pid_t pid)
    {
        if(pid < 0)
            return -1;
        int status = 0;
        if(waitpid(pid, &status, 0) < 0)
            return -1;
        return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    }

    inline int runWorker(std::string const&              filter,
                         std::vector<std::string> const& env      = {},
                         std::string const&              errorLog = {})
    {
        return waitWorker(spawnWorker(filter, env, errorLog));
    }
} // namespace local_kernel_test
