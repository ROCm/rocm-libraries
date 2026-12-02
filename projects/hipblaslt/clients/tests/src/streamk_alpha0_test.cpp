// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// alpha == 0 with a NaN-filled workspace must leave D == beta * C.
//
// Aimed at the static StreamK parallel reduction: every part of a split tile
// stores its partial to its own M x N workspace slot, and the PostGSU kernel
// sums all the slots before it applies alpha and beta. A slot the kernel skips
// still holds what the workspace held before the call, and NaN * 0 is NaN.
//
// The problems have few tiles and a long K, so origami picks the parallel
// reduction for the StreamK candidates. Every heuristic candidate is checked.
// The test also resolves each candidate's StreamK launch from the library
// metadata and counts the SK3 and SK5 static launches that take the parallel
// reduction; with none it skips, since it would then not cover that path.
//
// The suite name carries "pre_checkin" so the ctest tiers select it (see
// clients/tests/test_categories.yaml).

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <hipblaslt/hipblaslt.h>

#include <Tensile/AMDGPU.hpp>
#include <Tensile/ContractionProblem.hpp>
#include <Tensile/ContractionSolution.hpp>
#include <Tensile/MasterSolutionLibrary.hpp>
#include <Tensile/Tensile.hpp>
#include <Tensile/hip/HipHardware.hpp>

#include "streamk_test_util.hpp"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace
{
    using streamk_test::gpuAvailable;

    constexpr int kMaxCandidates = 32;

    using ContractionLibrary
        = TensileLite::MasterSolutionLibrary<TensileLite::ContractionProblemGemm>;

    template <typename T>
    struct DeviceBuffer
    {
        T* ptr = nullptr;
        ~DeviceBuffer()
        {
            static_cast<void>(hipFree(ptr));
        }
    };

    // Small integers are exact in bf16; truncating their f32 bits is exact.
    uint16_t toBf16(float f)
    {
        uint32_t u;
        std::memcpy(&u, &f, sizeof(u));
        return static_cast<uint16_t>(u >> 16);
    }

    float fromBf16(uint16_t b)
    {
        const uint32_t u = static_cast<uint32_t>(b) << 16;
        float          f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    }

    // rocblaslt_find_library_relative_path has hidden visibility, so its probe
    // order for the Tensile library root is mirrored rather than called.
    std::vector<std::filesystem::path> libraryRootCandidates()
    {
        std::vector<std::filesystem::path> roots;
        if(const char* env = std::getenv("HIPBLASLT_TENSILE_LIBPATH"))
            roots.emplace_back(env);

        std::string binary;
#ifdef _WIN32
        HMODULE hModule = GetModuleHandleA("libhipblaslt.dll");
        if(hModule == nullptr)
            hModule = GetModuleHandleA("hipblaslt.dll");
        if(hModule != nullptr)
        {
            std::string raw(MAX_PATH, '\0');
            const DWORD n = GetModuleFileNameA(hModule, raw.data(), static_cast<DWORD>(raw.size()));
            if(n > 0 && n < raw.size())
                binary = raw.substr(0, n);
        }
#else
        // dlsym, not &hipblasLtCreate: the latter is this binary's PLT stub.
        Dl_info info{};
        void*   entry = dlsym(RTLD_DEFAULT, "hipblasLtCreate");
        if(entry != nullptr && dladdr(entry, &info) != 0 && info.dli_fname != nullptr)
            binary = info.dli_fname;
#endif
        if(!binary.empty())
        {
            std::error_code       ec;
            std::filesystem::path resolved = std::filesystem::weakly_canonical(binary, ec);
            if(ec)
                resolved = binary;
            const std::filesystem::path libDir = resolved.parent_path();
            roots.push_back(libDir / "hipblaslt" / "library");
            roots.push_back(libDir.parent_path() / "Tensile" / "library");
            roots.push_back(libDir / "library");
        }
        return roots;
    }

    // The lazy master library the runtime loads, opened for its metadata only.
    std::shared_ptr<ContractionLibrary> masterLibrary(std::string& reason)
    {
        static std::string                         failure;
        static std::shared_ptr<ContractionLibrary> library = [] {
            hipDeviceProp_t props{};
            int             device = 0;
            if(hipGetDevice(&device) != hipSuccess
               || hipGetDeviceProperties(&props, device) != hipSuccess)
            {
                failure = "could not query the current device";
                return std::shared_ptr<ContractionLibrary>();
            }
            // gcnArchName carries feature suffixes that never appear in the filename.
            const std::string arch      = props.gcnArchName;
            const std::string processor = arch.substr(0, arch.find(':'));

            std::string tried;
            for(const auto& root : libraryRootCandidates())
            {
                const std::filesystem::path logical
                    = root / processor / ("TensileLibrary_lazy_" + processor + ".dat");
                tried += (tried.empty() ? "" : ", ") + logical.string();
                if(!std::filesystem::exists(logical)
                   && !std::filesystem::exists(logical.string() + ".zlib"))
                    continue;

                auto master = std::dynamic_pointer_cast<ContractionLibrary>(
                    TensileLite::LoadLibraryFile<TensileLite::ContractionProblemGemm>(
                        logical.string()));
                if(master && master->initLibraryMapping(logical.string()))
                    return master;
            }
            failure = "no Tensile library found for " + processor + "; tried " + tried;
            return std::shared_ptr<ContractionLibrary>();
        }();

        reason = failure;
        return library;
    }

    struct Shape
    {
        int64_t m, n, k, batch;
    };

    // StreamK launches of the candidates, as solve() resolves them.
    struct LaunchCount
    {
        int         sk3Parallel       = 0; // SK3 (StaticGrid), parallel reduction
        int         sk5StaticParallel = 0; // SK5 (Hybrid) on its static sub-path, parallel
        int         otherStreamK      = 0; // tree, DP only, or dynamic
        int         notStreamK        = 0;
        int         unresolved        = 0;
        std::string reason;
    };

    // Classify one candidate from its solution metadata. The Tensile problem
    // mirrors the hipBLASLt one (column-major NT, packed batches) and carries
    // the workspace the launch gets, which decides the workspace-DP fallback.
    void classify(const Shape&                            s,
                  const hipblasLtMatmulHeuristicResult_t& candidate,
                  LaunchCount&                            count)
    {
        static const std::shared_ptr<TensileLite::Hardware> hardware
            = TensileLite::hip::GetCurrentDevice();
        if(!hardware)
        {
            count.reason = "could not describe the current device to TensileLite";
            count.unresolved++;
            return;
        }
        auto library = masterLibrary(count.reason);
        if(!library)
        {
            count.unresolved++;
            return;
        }

        hipblasLtMatmulAlgo_t algo     = candidate.algo;
        const int             index    = hipblaslt_ext::getIndexFromAlgo(algo);
        auto                  solution = library->getSolutionByIndex(*hardware, index);
        if(!solution)
        {
            count.reason = "solution index " + std::to_string(index) + " is not in the library";
            count.unresolved++;
            return;
        }
        if(!solution->isStreamK())
        {
            count.notStreamK++;
            return;
        }

        const size_t m = s.m, n = s.n, k = s.k;
        auto         problem
            = TensileLite::ContractionProblemGemm::GEMM_Strides(false,
                                                                true,
                                                                rocisa::DataType::BFloat16,
                                                                rocisa::DataType::BFloat16,
                                                                rocisa::DataType::BFloat16,
                                                                rocisa::DataType::BFloat16,
                                                                m,
                                                                n,
                                                                k,
                                                                static_cast<size_t>(s.batch),
                                                                m,
                                                                m * k,
                                                                n,
                                                                n * k,
                                                                m,
                                                                m * n,
                                                                m,
                                                                m * n,
                                                                2.0);
        problem.setAlphaType(rocisa::DataType::Float);
        problem.setBetaType(rocisa::DataType::Float);
        problem.setWorkspaceSize(candidate.workspaceSize);

        const auto decisions = solution->computeStreamKDecisions(problem, *hardware);
        const bool parallel  = decisions.reduction == origami::reduction_t::parallel
                              && !decisions.isDynamic && !decisions.dpOnly;
        const auto assignment = solution->sizeMapping.workAssignment;
        if(parallel && assignment == TensileLite::WorkAssignment::StaticGrid)
            count.sk3Parallel++;
        else if(parallel && assignment == TensileLite::WorkAssignment::Hybrid)
            count.sk5StaticParallel++;
        else
            count.otherStreamK++;
    }

    // bf16 NT GEMM with f32 compute, alpha 0, beta 2, static tile scheduling.
    // Every candidate must leave D == beta * C bit for bit.
    void runAlphaZeroNaNWorkspace(const Shape& s)
    {
        const int64_t     m = s.m, n = s.n, k = s.k, batch = s.batch;
        const std::string label = std::to_string(m) + "x" + std::to_string(n) + "x"
                                  + std::to_string(k) + " batch " + std::to_string(batch);

        // Releases every handle and buffer on any early return.
        streamk_test::Resources r;
        DeviceBuffer<uint16_t>  dC;
        ASSERT_EQ(hipblasLtCreate(&r.handle), HIPBLAS_STATUS_SUCCESS);

        // C and D share one layout.
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&r.layA, HIP_R_16BF, m, k, m),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&r.layB, HIP_R_16BF, n, k, n),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&r.layD, HIP_R_16BF, m, n, m),
                  HIPBLAS_STATUS_SUCCESS);
        if(batch > 1)
        {
            // Batches packed back to back in A, B and C/D.
            const int32_t                 count      = static_cast<int32_t>(batch);
            const int64_t                 strides[3] = {m * k, n * k, m * n};
            const hipblasLtMatrixLayout_t lays[3]    = {r.layA, r.layB, r.layD};
            for(int i = 0; i < 3; i++)
            {
                ASSERT_EQ(hipblasLtMatrixLayoutSetAttribute(
                              lays[i], HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &count, sizeof(count)),
                          HIPBLAS_STATUS_SUCCESS);
                ASSERT_EQ(
                    hipblasLtMatrixLayoutSetAttribute(lays[i],
                                                      HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                                      &strides[i],
                                                      sizeof(strides[i])),
                    HIPBLAS_STATUS_SUCCESS);
            }
        }

        ASSERT_EQ(hipblasLtMatmulDescCreate(&r.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
                  HIPBLAS_STATUS_SUCCESS);
        const hipblasOperation_t opN = HIPBLAS_OP_N, opT = HIPBLAS_OP_T;
        ASSERT_EQ(hipblasLtMatmulDescSetAttribute(
                      r.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN)),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatmulDescSetAttribute(
                      r.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opT, sizeof(opT)),
                  HIPBLAS_STATUS_SUCCESS);
        const int32_t schedOff = HIPBLASLT_STREAMK_TILE_SCHEDULING_OFF;
        ASSERT_EQ(hipblasLtMatmulDescSetAttribute(r.desc,
                                                  HIPBLASLT_MATMUL_DESC_STREAMK_TILE_SCHEDULING_EXT,
                                                  &schedOff,
                                                  sizeof(schedOff)),
                  HIPBLAS_STATUS_SUCCESS);

        const uint64_t wsBudget = streamk_test::kWsBudgetBytes;
        ASSERT_EQ(hipblasLtMatmulPreferenceCreate(&r.pref), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(
            hipblasLtMatmulPreferenceSetAttribute(
                r.pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsBudget, sizeof(wsBudget)),
            HIPBLAS_STATUS_SUCCESS);

        std::vector<hipblasLtMatmulHeuristicResult_t> results(kMaxCandidates);
        int                                           returned = 0;
        ASSERT_EQ(hipblasLtMatmulAlgoGetHeuristic(r.handle,
                                                  r.desc,
                                                  r.layA,
                                                  r.layB,
                                                  r.layD,
                                                  r.layD,
                                                  r.pref,
                                                  kMaxCandidates,
                                                  results.data(),
                                                  &returned),
                  HIPBLAS_STATUS_SUCCESS);
        if(returned == 0)
            GTEST_SKIP() << "No solution for " << label;

        const size_t elemsA = m * k * batch, elemsB = n * k * batch, elemsC = m * n * batch;
        std::vector<uint16_t> hC(elemsC), hD(elemsC);
        for(size_t i = 0; i < elemsC; i++)
            hC[i] = toBf16(static_cast<float>(static_cast<int>(i % 7) - 3));

        size_t wsBytes = 0;
        for(int i = 0; i < returned; i++)
            wsBytes = std::max(wsBytes, results[i].workspaceSize);

        void* dD  = nullptr;
        void* dWs = nullptr;
        ASSERT_EQ(hipMalloc(&r.dA, elemsA * sizeof(uint16_t)), hipSuccess);
        ASSERT_EQ(hipMalloc(&r.dB, elemsB * sizeof(uint16_t)), hipSuccess);
        ASSERT_EQ(hipMalloc(&dC.ptr, elemsC * sizeof(uint16_t)), hipSuccess);
        ASSERT_EQ(hipMalloc(&dD, elemsC * sizeof(uint16_t)), hipSuccess);
        r.dD.push_back(dD);
        if(wsBytes > 0)
        {
            ASSERT_EQ(hipMalloc(&dWs, wsBytes), hipSuccess);
            r.dWs.push_back(dWs);
        }

        // A and B only need to be finite: 0x3f3f is about 0.75.
        ASSERT_EQ(hipMemset(r.dA, 0x3f, elemsA * sizeof(uint16_t)), hipSuccess);
        ASSERT_EQ(hipMemset(r.dB, 0x3f, elemsB * sizeof(uint16_t)), hipSuccess);
        ASSERT_EQ(hipMemcpy(dC.ptr, hC.data(), elemsC * sizeof(uint16_t), hipMemcpyHostToDevice),
                  hipSuccess);

        LaunchCount count;
        const float alpha = 0.f, beta = 2.f;
        for(int i = 0; i < returned; i++)
        {
            classify(s, results[i], count);

            // 0xff bytes are a NaN in every float format the workspace can hold.
            if(wsBytes > 0)
                EXPECT_EQ(hipMemset(dWs, 0xff, wsBytes), hipSuccess);
            EXPECT_EQ(hipMemset(dD, 0, elemsC * sizeof(uint16_t)), hipSuccess);

            EXPECT_EQ(hipblasLtMatmul(r.handle,
                                      r.desc,
                                      &alpha,
                                      r.dA,
                                      r.layA,
                                      r.dB,
                                      r.layB,
                                      &beta,
                                      dC.ptr,
                                      r.layD,
                                      dD,
                                      r.layD,
                                      &results[i].algo,
                                      dWs,
                                      results[i].workspaceSize,
                                      nullptr),
                      HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(hipDeviceSynchronize(), hipSuccess);

            EXPECT_EQ(hipMemcpy(hD.data(), dD, elemsC * sizeof(uint16_t), hipMemcpyDeviceToHost),
                      hipSuccess);
            size_t mismatches = 0, first = 0;
            for(size_t e = 0; e < elemsC; e++)
            {
                if(hD[e] != toBf16(beta * fromBf16(hC[e])) && mismatches++ == 0)
                    first = e;
            }
            EXPECT_EQ(mismatches, 0u)
                << label << " candidate " << i << " ("
                << hipblaslt_ext::getKernelNameFromAlgo(r.handle, results[i].algo)
                << "): D != beta*C at " << mismatches << " of " << elemsC << " elements (first "
                << first << ": got " << fromBf16(hD[first]) << ", want "
                << beta * fromBf16(hC[first]) << ")";
        }

        const std::string summary = label + ": " + std::to_string(returned) + " candidates, "
                                    + std::to_string(count.sk3Parallel) + " SK3 parallel, "
                                    + std::to_string(count.sk5StaticParallel)
                                    + " SK5 static parallel, " + std::to_string(count.otherStreamK)
                                    + " other StreamK, " + std::to_string(count.notStreamK)
                                    + " not StreamK, " + std::to_string(count.unresolved)
                                    + " unresolved";
        std::cout << "[ INFO     ] " << summary << std::endl;

        if(count.sk3Parallel + count.sk5StaticParallel == 0 && !::testing::Test::HasFailure())
            GTEST_SKIP() << "No candidate launches SK3 or SK5 static with the parallel "
                            "reduction, so the alpha == 0 parallel path went untested ("
                         << summary << (count.reason.empty() ? "" : "; " + count.reason) << ")";
    }

    // 64 tiles of 256 x 256 with a long K.
    TEST(StreamKParallelAlphaZero_pre_checkin, NaNWorkspaceLeavesBetaC)
    {
        if(!gpuAvailable())
            GTEST_SKIP() << "No GPU available";
        runAlphaZeroNaNWorkspace({2048, 2048, 8192, 1});
    }

    // 16 tiles with a huge K: many parts per tile.
    TEST(StreamKParallelAlphaZero_pre_checkin, NaNWorkspaceLeavesBetaCFewTiles)
    {
        if(!gpuAvailable())
            GTEST_SKIP() << "No GPU available";
        runAlphaZeroNaNWorkspace({1024, 1024, 65536, 1});
    }

    // Edge tiles in M and N, three batches and a K tail: M, N and K are not
    // multiples of the macro tile or DepthU.
    TEST(StreamKParallelAlphaZero_pre_checkin, NaNWorkspaceLeavesBetaCEdgeBatchTail)
    {
        if(!gpuAvailable())
            GTEST_SKIP() << "No GPU available";
        runAlphaZeroNaNWorkspace({1000, 760, 12328, 3});
    }
} // namespace
