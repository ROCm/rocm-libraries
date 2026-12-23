// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Tuning file tests.
//
// Each case writes a tuning file the way hipblaslt-bench does, points
// HIPBLASLT_TUNING_OVERRIDE_FILE or cache mode at it, and asserts on the
// solution index the heuristic hands back or the matmul launches, and on the
// library's own counters. Rows are built from solutions the heuristic itself
// offers for the problem, so every recorded index is real and only the
// recorded name or build decides whether it is used.
//
// The tuning variables are read on first use and each file is loaded once per
// process, so each case starts from hipblaslt_tuning_reset_for_test().

#include "client_process.hpp"
#include "solution_uid.hpp"
#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <hipblaslt/hipblaslt.h>

#include "../../../library/src/amd_detail/rocblaslt/src/include/device_identity_for_test.hpp"
#include "../../../library/src/amd_detail/rocblaslt/src/include/rocblaslt_adaptive_sm_count.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>
#include <streambuf>
#include <string>
#include <thread>
#include <utility>
#include <vector>

extern "C" void   hipblaslt_tuning_reset_for_test();
extern "C" int    hipblaslt_tuning_last_launch_for_test();
extern "C" size_t hipblaslt_tuning_stats_for_test(uint64_t* values, size_t count);

namespace
{
    // One fp16 NN problem throughout. Large enough that the heuristic offers
    // several distinct solutions, which the stale-entry cases need.
    constexpr int64_t kM = 1024;
    constexpr int64_t kN = 512;
    constexpr int64_t kK = 1024;

    constexpr uint64_t kWorkspaceBytes = 32 * 1024 * 1024;

    bool gpuAvailable()
    {
        int deviceCount = 0;
        return hipGetDeviceCount(&deviceCount) == hipSuccess && deviceCount > 0;
    }

    std::string tempTuningPath(const char* stem)
    {
        std::ostringstream oss;
        const auto         pid = hipblaslt_clients::processId();
        oss << ::testing::TempDir() << "hipblaslt_" << stem << "_" << static_cast<long long>(pid)
            << ".tuning";
        return oss.str();
    }

    /** The descriptors of the one problem these cases run, for a given handle. */
    struct Problem
    {
        hipblasLtMatrixLayout_t     layoutA = nullptr;
        hipblasLtMatrixLayout_t     layoutB = nullptr;
        hipblasLtMatrixLayout_t     layoutC = nullptr;
        hipblasLtMatmulDesc_t       desc    = nullptr;
        hipblasLtMatmulPreference_t pref    = nullptr;

        // `streamK`: a HIPBLASLT_MATMUL_DESC_STREAMK_TILE_SCHEDULING_EXT value,
        // or none to keep the desc's default.
        bool create(std::optional<int32_t> streamK = std::nullopt)
        {
            if(hipblasLtMatrixLayoutCreate(&layoutA, HIP_R_16F, kM, kK, kM)
                   != HIPBLAS_STATUS_SUCCESS
               || hipblasLtMatrixLayoutCreate(&layoutB, HIP_R_16F, kK, kN, kK)
                      != HIPBLAS_STATUS_SUCCESS
               || hipblasLtMatrixLayoutCreate(&layoutC, HIP_R_16F, kM, kN, kM)
                      != HIPBLAS_STATUS_SUCCESS
               || hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F)
                      != HIPBLAS_STATUS_SUCCESS
               || hipblasLtMatmulPreferenceCreate(&pref) != HIPBLAS_STATUS_SUCCESS)
                return false;

            if(streamK
               && hipblasLtMatmulDescSetAttribute(desc,
                                                  HIPBLASLT_MATMUL_DESC_STREAMK_TILE_SCHEDULING_EXT,
                                                  &*streamK,
                                                  sizeof(*streamK))
                      != HIPBLAS_STATUS_SUCCESS)
                return false;

            const uint64_t maxWs = kWorkspaceBytes;
            return hipblasLtMatmulPreferenceSetAttribute(
                       pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &maxWs, sizeof(maxWs))
                   == HIPBLAS_STATUS_SUCCESS;
        }

        ~Problem()
        {
            if(pref)
                hipblasLtMatmulPreferenceDestroy(pref);
            if(desc)
                hipblasLtMatmulDescDestroy(desc);
            if(layoutC)
                hipblasLtMatrixLayoutDestroy(layoutC);
            if(layoutB)
                hipblasLtMatrixLayoutDestroy(layoutB);
            if(layoutA)
                hipblasLtMatrixLayoutDestroy(layoutA);
        }
    };

    /** A UID as hipblaslt-bench writes it in a tuning row. */
    std::string uidText(uint64_t uid)
    {
        return hipblaslt_client::format_solution_uid(uid);
    }

    struct Identity
    {
        int         index = -1;
        std::string kernelName;
        uint64_t    uid = 0; // 0 when the solution has none
    };

    /**
     * Distinct solutions the heuristic offers for the problem, best first, with
     * the name each one's index resolves to. Read with no tuning file in play.
     */
    std::vector<Identity> candidateIdentities(int want)
    {
        std::vector<Identity> found;

        hipblasLtHandle_t handle = nullptr;
        if(hipblasLtCreate(&handle) != HIPBLAS_STATUS_SUCCESS)
            return found;

        {
            Problem                                       problem;
            std::vector<hipblasLtMatmulHeuristicResult_t> heuristic(want);
            int                                           returned = 0;
            if(problem.create()
               && hipblasLtMatmulAlgoGetHeuristic(handle,
                                                  problem.desc,
                                                  problem.layoutA,
                                                  problem.layoutB,
                                                  problem.layoutC,
                                                  problem.layoutC,
                                                  problem.pref,
                                                  want,
                                                  heuristic.data(),
                                                  &returned)
                      == HIPBLAS_STATUS_SUCCESS)
            {
                for(int i = 0; i < returned; i++)
                {
                    Identity id;
                    id.index      = hipblaslt_ext::getIndexFromAlgo(heuristic[i].algo);
                    id.kernelName = hipblaslt_ext::getKernelNameFromAlgo(handle, heuristic[i].algo);
                    id.uid        = hipblaslt_ext::getUidFromAlgo(handle, heuristic[i].algo);
                    if(id.kernelName.empty())
                        continue;

                    bool seen = false;
                    for(const auto& other : found)
                        seen = seen || other.index == id.index;
                    if(!seen)
                        found.push_back(id);
                }
            }
        }

        hipblasLtDestroy(handle);
        return found;
    }

    /** The kernel an index resolves to in this build, or empty. */
    std::string kernelNameOf(int index)
    {
        std::string       name;
        hipblasLtHandle_t handle = nullptr;
        if(hipblasLtCreate(&handle) != HIPBLAS_STATUS_SUCCESS)
            return name;

        std::vector<int>                              indexes{index};
        std::vector<hipblasLtMatmulHeuristicResult_t> results;
        if(hipblaslt_ext::getAlgosFromIndex(handle, indexes, results) == HIPBLAS_STATUS_SUCCESS
           && !results.empty())
            name = hipblaslt_ext::getKernelNameFromAlgo(handle, results[0].algo);

        hipblasLtDestroy(handle);
        return name;
    }

    /** The build this library reports, as hipblaslt-bench records it. */
    std::string buildStamp()
    {
        std::string       stamp;
        hipblasLtHandle_t handle = nullptr;
        if(hipblasLtCreate(&handle) == HIPBLAS_STATUS_SUCCESS)
        {
            char rev[128] = {};
            if(hipblasLtGetGitRevision(handle, rev) == HIPBLAS_STATUS_SUCCESS)
                stamp = rev;
            hipblasLtDestroy(handle);
        }
        return stamp;
    }

    /**
     * One heuristic query and matmul through the C API.
     *
     * selectedIndex is the solution the heuristic returned first, which with a
     * tuning file in play is the entry replay chose; returnedCount is how many
     * it returned for the requested count.
     */
    bool runGemm(int* selectedIndex, int requested = 1, int* returnedCount = nullptr)
    {
        hipblasLtHandle_t handle = nullptr;
        if(hipblasLtCreate(&handle) != HIPBLAS_STATUS_SUCCESS)
            return false;

        void* dA  = nullptr;
        void* dB  = nullptr;
        void* dC  = nullptr;
        void* dWs = nullptr;

        bool ok = hipMalloc(&dA, kM * kK * sizeof(uint16_t)) == hipSuccess
                  && hipMalloc(&dB, kK * kN * sizeof(uint16_t)) == hipSuccess
                  && hipMalloc(&dC, kM * kN * sizeof(uint16_t)) == hipSuccess
                  && hipMalloc(&dWs, kWorkspaceBytes) == hipSuccess
                  && hipMemset(dA, 0, kM * kK * sizeof(uint16_t)) == hipSuccess
                  && hipMemset(dB, 0, kK * kN * sizeof(uint16_t)) == hipSuccess
                  && hipMemset(dC, 0, kM * kN * sizeof(uint16_t)) == hipSuccess;

        {
            Problem problem;
            ok = ok && problem.create();

            std::vector<hipblasLtMatmulHeuristicResult_t> heuristic(requested);
            int                                           returned = 0;
            ok                                                     = ok
                 && hipblasLtMatmulAlgoGetHeuristic(handle,
                                                    problem.desc,
                                                    problem.layoutA,
                                                    problem.layoutB,
                                                    problem.layoutC,
                                                    problem.layoutC,
                                                    problem.pref,
                                                    requested,
                                                    heuristic.data(),
                                                    &returned)
                        == HIPBLAS_STATUS_SUCCESS
                 && returned > 0;

            if(ok)
            {
                if(selectedIndex)
                    *selectedIndex = hipblaslt_ext::getIndexFromAlgo(heuristic[0].algo);
                if(returnedCount)
                    *returnedCount = returned;

                const float alpha = 1.0f;
                const float beta  = 0.0f;
                ok                = hipblasLtMatmul(handle,
                                     problem.desc,
                                     &alpha,
                                     dA,
                                     problem.layoutA,
                                     dB,
                                     problem.layoutB,
                                     &beta,
                                     dC,
                                     problem.layoutC,
                                     dC,
                                     problem.layoutC,
                                     &heuristic[0].algo,
                                     dWs,
                                     kWorkspaceBytes,
                                     nullptr)
                         == HIPBLAS_STATUS_SUCCESS
                     && hipDeviceSynchronize() == hipSuccess;
            }
        }

        static_cast<void>(hipFree(dWs));
        static_cast<void>(hipFree(dC));
        static_cast<void>(hipFree(dB));
        static_cast<void>(hipFree(dA));
        hipblasLtDestroy(handle);
        return ok;
    }

    /**
     * One heuristic query through the C API on a handle created on
     * `handleDevice`, made while `currentDevice` is the thread's device.
     * selectedIndex is the solution it returned first.
     */
    bool heuristicIndexFromAnotherDevice(int handleDevice, int currentDevice, int* selectedIndex)
    {
        if(hipSetDevice(handleDevice) != hipSuccess)
            return false;
        hipblasLtHandle_t handle = nullptr;
        if(hipblasLtCreate(&handle) != HIPBLAS_STATUS_SUCCESS)
            return false;

        bool ok = hipSetDevice(currentDevice) == hipSuccess;
        {
            Problem problem;
            ok = ok && problem.create();

            hipblasLtMatmulHeuristicResult_t heuristic[1];
            int                              returned = 0;
            ok                                        = ok
                 && hipblasLtMatmulAlgoGetHeuristic(handle,
                                                    problem.desc,
                                                    problem.layoutA,
                                                    problem.layoutB,
                                                    problem.layoutC,
                                                    problem.layoutC,
                                                    problem.pref,
                                                    1,
                                                    heuristic,
                                                    &returned)
                        == HIPBLAS_STATUS_SUCCESS
                 && returned > 0;
            if(ok)
                *selectedIndex = hipblaslt_ext::getIndexFromAlgo(heuristic[0].algo);
        }
        hipblasLtDestroy(handle);
        return ok;
    }

    /** Names each device apart, as two devices of one model are not. */
    int fakeDeviceIdentity(int deviceId, char* archName, size_t archNameSize, int32_t* cuCount)
    {
        std::snprintf(archName, archNameSize, "gfxtest-device%d", deviceId);
        *cuCount = 1000 + deviceId;
        return 1;
    }

    /**
     * The heuristic query through the C++ extension API, for the same shape
     * with every matrix of `type`.
     */
    bool extHeuristicIndex(int*                 selectedIndex,
                           hipDataType          type    = HIP_R_16F,
                           hipblasComputeType_t compute = HIPBLAS_COMPUTE_32F)
    {
        hipblasLtHandle_t handle = nullptr;
        if(hipblasLtCreate(&handle) != HIPBLAS_STATUS_SUCCESS)
            return false;

        const size_t elementBytes = type == HIP_R_32F ? sizeof(float) : sizeof(uint16_t);

        void* dA = nullptr;
        void* dB = nullptr;
        void* dC = nullptr;
        bool  ok = hipMalloc(&dA, kM * kK * elementBytes) == hipSuccess
                  && hipMalloc(&dB, kK * kN * elementBytes) == hipSuccess
                  && hipMalloc(&dC, kM * kN * elementBytes) == hipSuccess;

        if(ok)
        {
            const float alpha = 1.0f;
            const float beta  = 0.0f;

            hipblaslt_ext::GemmPreference pref;
            pref.setMaxWorkspaceBytes(kWorkspaceBytes);

            hipblaslt_ext::Gemm gemm(
                handle, HIPBLAS_OP_N, HIPBLAS_OP_N, type, type, type, type, compute);

            hipblaslt_ext::GemmEpilogue epilogue;
            hipblaslt_ext::GemmInputs   inputs;
            inputs.setA(dA);
            inputs.setB(dB);
            inputs.setC(dC);
            inputs.setD(dC);
            inputs.setAlpha(&alpha);
            inputs.setBeta(&beta);
            gemm.setProblem(kM, kN, kK, 1, epilogue, inputs);

            std::vector<hipblasLtMatmulHeuristicResult_t> results;
            ok = gemm.algoGetHeuristic(1, pref, results) == HIPBLAS_STATUS_SUCCESS
                 && !results.empty();
            if(ok)
                *selectedIndex = hipblaslt_ext::getIndexFromAlgo(results[0].algo);
        }

        static_cast<void>(hipFree(dC));
        static_cast<void>(hipFree(dB));
        static_cast<void>(hipFree(dA));
        hipblasLtDestroy(handle);
        return ok;
    }

    /** The heuristic query for a grouped GEMM of two copies of the problem. */
    bool groupedHeuristicIndex(int* selectedIndex)
    {
        hipblasLtHandle_t handle = nullptr;
        if(hipblasLtCreate(&handle) != HIPBLAS_STATUS_SUCCESS)
            return false;

        void* dA = nullptr;
        void* dB = nullptr;
        void* dC = nullptr;
        bool  ok = hipMalloc(&dA, kM * kK * sizeof(uint16_t)) == hipSuccess
                  && hipMalloc(&dB, kK * kN * sizeof(uint16_t)) == hipSuccess
                  && hipMalloc(&dC, kM * kN * sizeof(uint16_t)) == hipSuccess;

        if(ok)
        {
            const float alpha = 1.0f;
            const float beta  = 0.0f;

            hipblaslt_ext::GemmPreference pref;
            pref.setMaxWorkspaceBytes(kWorkspaceBytes);

            hipblaslt_ext::GroupedGemm grouped(handle,
                                               HIPBLAS_OP_N,
                                               HIPBLAS_OP_N,
                                               HIP_R_16F,
                                               HIP_R_16F,
                                               HIP_R_16F,
                                               HIP_R_16F,
                                               HIPBLAS_COMPUTE_32F);

            std::vector<int64_t>                     m(2, kM), n(2, kN), k(2, kK), batch(2, 1);
            std::vector<hipblaslt_ext::GemmEpilogue> epilogue(2);
            std::vector<hipblaslt_ext::GemmInputs>   inputs(2);
            for(auto& in : inputs)
            {
                in.setA(dA);
                in.setB(dB);
                in.setC(dC);
                in.setD(dC);
                in.setAlpha(&alpha);
                in.setBeta(&beta);
            }

            std::vector<hipblasLtMatmulHeuristicResult_t> results;
            ok = grouped.setProblem(m, n, k, batch, epilogue, inputs) == HIPBLAS_STATUS_SUCCESS
                 && grouped.algoGetHeuristic(1, pref, results) == HIPBLAS_STATUS_SUCCESS
                 && !results.empty();
            if(ok)
                *selectedIndex = hipblaslt_ext::getIndexFromAlgo(results[0].algo);
        }

        static_cast<void>(hipFree(dC));
        static_cast<void>(hipFree(dB));
        static_cast<void>(hipFree(dA));
        hipblasLtDestroy(handle);
        return ok;
    }

    /** The library's tallies, in the order hipblaslt_tuning_stats_for_test documents. */
    struct Counters
    {
        uint64_t loaded = 0, hits = 0, misses = 0, invalidated = 0;
        uint64_t shapes = 0, matched = 0, fellback = 0;
    };

    Counters counters()
    {
        uint64_t     v[7]  = {};
        const size_t known = hipblaslt_tuning_stats_for_test(v, 7);
        EXPECT_GE(known, 7u) << "the library reports fewer tallies than this reads";

        Counters c;
        c.loaded      = v[0];
        c.hits        = v[1];
        c.misses      = v[2];
        c.invalidated = v[3];
        c.shapes      = v[4];
        c.matched     = v[5];
        c.fellback    = v[6];
        return c;
    }

    uint16_t halfBits(float value)
    {
        const _Float16 h = static_cast<_Float16>(value);
        uint16_t       bits;
        std::memcpy(&bits, &h, sizeof(bits));
        return bits;
    }

    /** Where launchGemm takes the algo it hands hipblasLtMatmul from. */
    enum class AlgoFrom
    {
        Heuristic, // the heuristic's first result, queried just before the call
        Index, // a given solution index, the way a caller reuses one algo
        Null, // no algo, which leaves the choice to the library
    };

    /**
     * One matmul of the problem with separate C and D, reporting the solution
     * the library actually launched.
     *
     * verifyProduct fills A and B with ones and checks every element of D is k,
     * which proves the launched kernel ran on the caller's buffers.
     */
    bool launchGemm(AlgoFrom from, int index, int* launched, bool verifyProduct = false)
    {
        *launched = -1;

        hipblasLtHandle_t handle = nullptr;
        if(hipblasLtCreate(&handle) != HIPBLAS_STATUS_SUCCESS)
            return false;

        void* dA  = nullptr;
        void* dB  = nullptr;
        void* dC  = nullptr;
        void* dD  = nullptr;
        void* dWs = nullptr;

        bool ok = hipMalloc(&dA, kM * kK * sizeof(uint16_t)) == hipSuccess
                  && hipMalloc(&dB, kK * kN * sizeof(uint16_t)) == hipSuccess
                  && hipMalloc(&dC, kM * kN * sizeof(uint16_t)) == hipSuccess
                  && hipMalloc(&dD, kM * kN * sizeof(uint16_t)) == hipSuccess
                  && hipMalloc(&dWs, kWorkspaceBytes) == hipSuccess;

        if(ok)
        {
            const uint16_t              fill = verifyProduct ? halfBits(1.0f) : 0;
            const std::vector<uint16_t> a(static_cast<size_t>(kM * kK), fill);
            const std::vector<uint16_t> b(static_cast<size_t>(kK * kN), fill);
            ok = hipMemcpy(dA, a.data(), a.size() * sizeof(uint16_t), hipMemcpyHostToDevice)
                     == hipSuccess
                 && hipMemcpy(dB, b.data(), b.size() * sizeof(uint16_t), hipMemcpyHostToDevice)
                        == hipSuccess
                 && hipMemset(dC, 0, kM * kN * sizeof(uint16_t)) == hipSuccess
                 && hipMemset(dD, 0, kM * kN * sizeof(uint16_t)) == hipSuccess;
        }

        {
            Problem problem;
            ok = ok && problem.create();

            const float                  alpha   = 1.0f;
            const float                  beta    = 0.0f;
            hipblasLtMatmulAlgo_t        algo    = {};
            const hipblasLtMatmulAlgo_t* algoPtr = nullptr;

            if(ok && from == AlgoFrom::Heuristic)
            {
                hipblasLtMatmulHeuristicResult_t heuristic[1];
                int                              returned = 0;
                ok                                        = hipblasLtMatmulAlgoGetHeuristic(handle,
                                                     problem.desc,
                                                     problem.layoutA,
                                                     problem.layoutB,
                                                     problem.layoutC,
                                                     problem.layoutC,
                                                     problem.pref,
                                                     1,
                                                     heuristic,
                                                     &returned)
                         == HIPBLAS_STATUS_SUCCESS
                     && returned > 0;
                algo    = heuristic[0].algo;
                algoPtr = &algo;
            }
            else if(ok && from == AlgoFrom::Index)
            {
                std::vector<int>                              indexes{index};
                std::vector<hipblasLtMatmulHeuristicResult_t> results;
                ok = hipblaslt_ext::getAlgosFromIndex(handle, indexes, results)
                         == HIPBLAS_STATUS_SUCCESS
                     && !results.empty();
                if(ok)
                {
                    algo    = results[0].algo;
                    algoPtr = &algo;
                }
            }

            if(ok)
            {
                ok = hipblasLtMatmul(handle,
                                     problem.desc,
                                     &alpha,
                                     dA,
                                     problem.layoutA,
                                     dB,
                                     problem.layoutB,
                                     &beta,
                                     dC,
                                     problem.layoutC,
                                     dD,
                                     problem.layoutC,
                                     algoPtr,
                                     dWs,
                                     kWorkspaceBytes,
                                     nullptr)
                         == HIPBLAS_STATUS_SUCCESS
                     && hipDeviceSynchronize() == hipSuccess;
                *launched = hipblaslt_tuning_last_launch_for_test();
            }
        }

        if(ok && verifyProduct)
        {
            std::vector<uint16_t> out(static_cast<size_t>(kM * kN), 0);
            ok = hipMemcpy(out.data(), dD, out.size() * sizeof(uint16_t), hipMemcpyDeviceToHost)
                 == hipSuccess;

            const uint16_t expected = halfBits(static_cast<float>(kK));
            for(size_t i = 0; ok && i < out.size(); i++)
                ok = out[i] == expected;
        }

        static_cast<void>(hipFree(dWs));
        static_cast<void>(hipFree(dD));
        static_cast<void>(hipFree(dC));
        static_cast<void>(hipFree(dB));
        static_cast<void>(hipFree(dA));
        hipblasLtDestroy(handle);
        return ok;
    }

    /**
     * Collects what the library writes to std::cerr while it is alive. It sees
     * nothing sent to a log file or written straight to file descriptor 2.
     */
    class CerrCapture
    {
    public:
        CerrCapture()
            : m_saved(std::cerr.rdbuf(m_buffer.rdbuf()))
        {
        }

        ~CerrCapture()
        {
            std::cerr.rdbuf(m_saved);
        }

        CerrCapture(const CerrCapture&)            = delete;
        CerrCapture& operator=(const CerrCapture&) = delete;

        std::string str() const
        {
            return m_buffer.str();
        }

    private:
        std::ostringstream m_buffer;
        std::streambuf*    m_saved;
    };

    /**
     * The logger reads its environment once per process, so a run with a level
     * or log file set sends tuning notices somewhere CerrCapture cannot see.
     */
    bool loggingEnvIsClean()
    {
        return getenv("HIPBLASLT_LOG_LEVEL") == nullptr && getenv("HIPBLASLT_LOG_MASK") == nullptr
               && getenv("HIPBLASLT_LOG_FILE") == nullptr;
    }

    struct Row
    {
        int                        index = -1;
        std::optional<std::string> kernelName;
        // a_type, b_type, c_type and compute_type, in the file's spelling.
        std::string types = "f16_r,f16_r,f16_r,f32_r";
        // The solution_uid cell, or no column.
        std::optional<std::string> solutionUid;
    };

    /** A row's header and value lines in hipblaslt-bench's layout, without line ends. */
    std::pair<std::string, std::string> rowLines(const Row& row)
    {
        std::string header
            = "transA,transB,batch_count,m,n,k,a_type,b_type,c_type,compute_type,solution_index";
        std::ostringstream value;
        value << "N,N,1," << kM << "," << kN << "," << kK << "," << row.types << "," << row.index;
        if(row.kernelName)
        {
            header += ",kernel_name";
            value << "," << *row.kernelName;
        }
        if(row.solutionUid)
        {
            header += ",solution_uid";
            value << "," << *row.solutionUid;
        }
        return {header, value.str()};
    }

    /** A row that names `named` by its UID and kernel but records `index`. */
    Row uidRow(const Identity& named, int index)
    {
        return {index, named.kernelName, "f16_r,f16_r,f16_r,f32_r", uidText(named.uid)};
    }

    /** A version line, then `body` exactly as given. An empty stamp writes no version line. */
    ::testing::AssertionResult writeRawTuningFile(const std::string& path,
                                                  const std::string& stamp,
                                                  const std::string& body)
    {
        std::ofstream out(path, std::ios::trunc);
        if(!out)
            return ::testing::AssertionFailure() << "could not open tuning file " << path;

        if(!stamp.empty())
            out << "Git Version: " << stamp << "\n";
        out << body;
        out.close();

        if(!out)
            return ::testing::AssertionFailure() << "could not write tuning file " << path;
        return ::testing::AssertionSuccess();
    }

    /**
     * A tuning file in hipblaslt-bench's layout: a version line, then a header
     * and a value row per entry, all for the problem these cases run. An empty
     * stamp writes no version line at all.
     */
    ::testing::AssertionResult writeTuningFile(const std::string&      path,
                                               const std::string&      stamp,
                                               const std::vector<Row>& rows)
    {
        std::string body;
        for(const auto& row : rows)
        {
            const auto [header, value] = rowLines(row);
            body += header + "\n" + value + "\n";
        }
        return writeRawTuningFile(path, stamp, body);
    }

    class TuningCache_pre_checkin : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            for(const char* name : kTuningVariables)
            {
                const char* value = getenv(name);
                m_savedEnv.emplace_back(name,
                                        value ? std::optional<std::string>(value) : std::nullopt);
            }

            if(!gpuAvailable())
                GTEST_SKIP() << "No GPU available";

            // Solutions are read with no file in play, so a user's own tuning
            // settings cannot decide what the cases below take as the default.
            for(const char* name : kTuningVariables)
                hipblaslt_clients::unsetEnv(name);
            hipblaslt_tuning_reset_for_test();

            m_path
                = tempTuningPath(::testing::UnitTest::GetInstance()->current_test_info()->name());
            std::remove(m_path.c_str());

            m_identities = candidateIdentities(8);
            m_stamp      = buildStamp();
        }

        void TearDown() override
        {
            std::remove(m_path.c_str());
            for(const auto& [name, value] : m_savedEnv)
            {
                if(value)
                    hipblaslt_clients::setEnv(name.c_str(), value->c_str(), 1);
                else
                    hipblaslt_clients::unsetEnv(name.c_str());
            }
            hipblaslt_tuning_reset_for_test();
        }

        /** Point the override variable at the file just written, starting clean. */
        void useTuningFile()
        {
            hipblaslt_clients::setEnv("HIPBLASLT_TUNING_OVERRIDE_FILE", m_path.c_str(), 1);
            hipblaslt_tuning_reset_for_test();
        }

        /** Cache mode on a path, which may be empty, starting clean. */
        void useCache(const std::string& path)
        {
            hipblaslt_clients::setEnv("HIPBLASLT_TUNING_MODE", "cache", 1);
            if(path.empty())
                hipblaslt_clients::unsetEnv("HIPBLASLT_TUNING_CACHE_PATH");
            else
                hipblaslt_clients::setEnv("HIPBLASLT_TUNING_CACHE_PATH", path.c_str(), 1);
            hipblaslt_tuning_reset_for_test();
        }

        /**
         * Skip unless the heuristic offers at least `count` solutions. A case
         * records a non-default one so that replaying it is distinguishable from
         * default selection.
         */
        bool haveSolutions(size_t count)
        {
            return m_identities.size() >= count;
        }

        /**
         * haveSolutions, where each of the first `count` also has a UID that
         * this build can look up. A build without a SolutionUID map, such as
         * one with HIPBLASLT_ENABLE_LAZY_LOAD=OFF, reports UIDs it cannot
         * resolve, and replays every row by index.
         */
        bool haveSolutionsWithUids(size_t count)
        {
            if(!haveSolutions(count))
                return false;
            hipblasLtHandle_t handle = nullptr;
            if(hipblasLtCreate(&handle) != HIPBLAS_STATUS_SUCCESS)
                return false;
            bool resolves = true;
            for(size_t i = 0; i < count && resolves; i++)
            {
                std::vector<hipblasLtMatmulHeuristicResult_t> found;
                resolves = m_identities[i].uid != 0
                           && hipblaslt_ext::getAlgosFromUid(handle, {m_identities[i].uid}, found)
                                  == HIPBLAS_STATUS_SUCCESS
                           && !found.empty();
            }
            hipblasLtDestroy(handle);
            return resolves;
        }

        static constexpr const char* kTuningVariables[] = {"HIPBLASLT_TUNING_OVERRIDE_FILE",
                                                           "HIPBLASLT_TUNING_MODE",
                                                           "HIPBLASLT_TUNING_CACHE_PATH"};

        std::string                                                     m_path;
        std::string                                                     m_stamp;
        std::vector<Identity>                                           m_identities;
        std::vector<std::pair<std::string, std::optional<std::string>>> m_savedEnv;
    };

    // A row whose recorded name still matches what its index resolves to is
    // replayed.
    TEST_F(TuningCache_pre_checkin, NamedEntryReplays)
    {
        if(!haveSolutions(2))
            GTEST_SKIP() << "the heuristic offers one solution for this problem";

        const auto& recorded = m_identities[1];
        ASSERT_TRUE(writeTuningFile(m_path, m_stamp, {{recorded.index, recorded.kernelName}}));
        useTuningFile();

        int selected = -1;
        ASSERT_TRUE(runGemm(&selected));
        EXPECT_EQ(selected, recorded.index);
    }

    // A row whose index now resolves to a different kernel is not launched: the
    // problem falls back to default selection.
    TEST_F(TuningCache_pre_checkin, EntryWhoseNameNoLongerMatchesIsRejected)
    {
        if(!haveSolutions(2))
            GTEST_SKIP() << "the heuristic offers one solution for this problem";

        ASSERT_TRUE(writeTuningFile(
            m_path, m_stamp, {{m_identities[1].index, std::string("NotARealKernel")}}));
        useTuningFile();

        int selected = -1;
        ASSERT_TRUE(runGemm(&selected));
        EXPECT_NE(selected, m_identities[1].index) << "a row naming another kernel was launched";
        EXPECT_EQ(selected, m_identities[0].index) << "did not fall back to default selection";
    }

    // The second row for a problem is judged on its own solution, even when the
    // first row is stale.
    TEST_F(TuningCache_pre_checkin, StaleFirstEntryDoesNotHideAValidSecond)
    {
        if(!haveSolutions(3))
            GTEST_SKIP() << "the heuristic offers fewer than three solutions for this problem";

        const auto& valid = m_identities[2];
        ASSERT_TRUE(writeTuningFile(m_path,
                                    m_stamp,
                                    {{m_identities[1].index, std::string("NotARealKernel")},
                                     {valid.index, valid.kernelName}}));
        useTuningFile();

        int selected = -1;
        ASSERT_TRUE(runGemm(&selected));
        EXPECT_EQ(selected, valid.index);
    }

    // A named row is trusted on its name, not on the file's version line.
    TEST_F(TuningCache_pre_checkin, NamedEntrySurvivesAnotherBuildsVersionLine)
    {
        if(!haveSolutions(2))
            GTEST_SKIP() << "the heuristic offers one solution for this problem";

        const auto& recorded = m_identities[1];
        ASSERT_TRUE(
            writeTuningFile(m_path, "not-this-build", {{recorded.index, recorded.kernelName}}));
        useTuningFile();

        int selected = -1;
        ASSERT_TRUE(runGemm(&selected));
        EXPECT_EQ(selected, recorded.index);
    }

    // A rebuild can give a solution another index. A row that records the
    // solution's UID still finds it, on both APIs, and its name is checked
    // against that solution rather than against what the old index names now.
    TEST_F(TuningCache_pre_checkin, UidEntryReplaysAfterItsIndexMoved)
    {
        if(!haveSolutions(3) || !haveSolutionsWithUids(2))
            GTEST_SKIP() << "the heuristic offers too few solutions with a UID for this problem";

        const auto& recorded = m_identities[1];
        ASSERT_TRUE(
            writeTuningFile(m_path, "not-this-build", {uidRow(recorded, m_identities[2].index)}));
        useTuningFile();

        int selected = -1;
        ASSERT_TRUE(runGemm(&selected));
        EXPECT_EQ(selected, recorded.index) << "replay did not follow the row's UID";

        int extSelected = -1;
        ASSERT_TRUE(extHeuristicIndex(&extSelected));
        EXPECT_EQ(extSelected, recorded.index) << "the C++ API did not follow the row's UID";
        EXPECT_EQ(counters().invalidated, 0u);
    }

    TEST_F(TuningCache_pre_checkin, CacheModeReplaysAUidEntryAfterItsIndexMoved)
    {
        if(!haveSolutions(3) || !haveSolutionsWithUids(2))
            GTEST_SKIP() << "the heuristic offers too few solutions with a UID for this problem";

        const auto& recorded = m_identities[1];
        ASSERT_TRUE(writeTuningFile(m_path, m_stamp, {uidRow(recorded, m_identities[2].index)}));
        useCache(m_path);

        int selected = -1;
        ASSERT_TRUE(runGemm(&selected));
        EXPECT_EQ(selected, recorded.index);

        int launched = -1;
        ASSERT_TRUE(launchGemm(AlgoFrom::Null, -1, &launched, true));
        EXPECT_EQ(launched, recorded.index) << "a matmul with no algo ignored the row's UID";

        const auto c = counters();
        EXPECT_GE(c.hits, 1u);
        EXPECT_EQ(c.invalidated, 0u);
    }

    // A UID this library does not know leaves the row to its index, exactly as
    // a row without one: replayed while the index still names the kernel.
    TEST_F(TuningCache_pre_checkin, UnknownUidFallsBackToTheIndex)
    {
        if(!haveSolutions(2))
            GTEST_SKIP() << "the heuristic offers one solution for this problem";

        const auto& recorded = m_identities[1];
        ASSERT_TRUE(writeTuningFile(m_path,
                                    m_stamp,
                                    {{recorded.index,
                                      recorded.kernelName,
                                      "f16_r,f16_r,f16_r,f32_r",
                                      uidText(UINT64_MAX)}}));
        useTuningFile();

        int selected = -1;
        ASSERT_TRUE(runGemm(&selected));
        EXPECT_EQ(selected, recorded.index);
    }

    // ...and refused when the index no longer names it.
    TEST_F(TuningCache_pre_checkin, UnknownUidWithAMovedIndexIsRejected)
    {
        if(!haveSolutions(3))
            GTEST_SKIP() << "the heuristic offers fewer than three solutions for this problem";

        const auto& recorded = m_identities[1];
        ASSERT_TRUE(writeTuningFile(m_path,
                                    m_stamp,
                                    {{m_identities[2].index,
                                      recorded.kernelName,
                                      "f16_r,f16_r,f16_r,f32_r",
                                      uidText(UINT64_MAX)}}));
        useCache(m_path);

        int selected = -1;
        ASSERT_TRUE(runGemm(&selected));
        EXPECT_EQ(selected, m_identities[0].index) << "did not fall back to default selection";
        EXPECT_EQ(counters().invalidated, 1u);
    }

    // A UID that names a solution with another name than the row records is
    // not trusted on its own: the row falls back to its index, and is replayed
    // only if the index still names the recorded kernel.
    TEST_F(TuningCache_pre_checkin, UidOfAnotherKernelFallsBackToTheIndex)
    {
        if(!haveSolutionsWithUids(3))
            GTEST_SKIP() << "the heuristic offers too few solutions with a UID for this problem";

        const auto& recorded = m_identities[1];
        ASSERT_TRUE(writeTuningFile(m_path,
                                    m_stamp,
                                    {{recorded.index,
                                      recorded.kernelName,
                                      "f16_r,f16_r,f16_r,f32_r",
                                      uidText(m_identities[2].uid)}}));
        useTuningFile();

        int selected = -1;
        ASSERT_TRUE(runGemm(&selected));
        EXPECT_EQ(selected, recorded.index);
        EXPECT_EQ(counters().invalidated, 0u);
    }

    TEST_F(TuningCache_pre_checkin, UidEntryWhoseNameMatchesNeitherSolutionIsRejected)
    {
        if(!haveSolutionsWithUids(2))
            GTEST_SKIP() << "the heuristic offers too few solutions with a UID for this problem";

        const auto& recorded = m_identities[1];
        ASSERT_TRUE(writeTuningFile(m_path,
                                    m_stamp,
                                    {{recorded.index,
                                      std::string("NotARealKernel"),
                                      "f16_r,f16_r,f16_r,f32_r",
                                      uidText(recorded.uid)}}));
        useCache(m_path);

        int selected = -1;
        ASSERT_TRUE(runGemm(&selected));
        EXPECT_EQ(selected, m_identities[0].index) << "did not fall back to default selection";
        EXPECT_EQ(counters().invalidated, 1u);
    }

    // A row without a name has nothing to be checked against, so it is used
    // only when the file was written by the running build.
    TEST_F(TuningCache_pre_checkin, UnnamedEntryFromThisBuildIsUsed)
    {
        if(!haveSolutions(2))
            GTEST_SKIP() << "the heuristic offers one solution for this problem";
        if(m_stamp.empty())
            GTEST_SKIP() << "this build reports no revision to write";

        ASSERT_TRUE(writeTuningFile(m_path, m_stamp, {{m_identities[1].index, std::nullopt}}));
        useTuningFile();

        int selected = -1;
        ASSERT_TRUE(runGemm(&selected));
        EXPECT_EQ(selected, m_identities[1].index);
    }

    TEST_F(TuningCache_pre_checkin, UnnamedEntryFromAnotherBuildIsIgnored)
    {
        if(!haveSolutions(2))
            GTEST_SKIP() << "the heuristic offers one solution for this problem";

        ASSERT_TRUE(
            writeTuningFile(m_path, "not-this-build", {{m_identities[1].index, std::nullopt}}));
        useTuningFile();

        int selected = -1;
        ASSERT_TRUE(runGemm(&selected));
        EXPECT_EQ(selected, m_identities[0].index);
    }

    // A row without a name has nothing to check its UID against, so its index
    // decides, as it did before the column existed, even when its UID names
    // another solution.
    TEST_F(TuningCache_pre_checkin, UnnamedEntryWithConflictingSelectorsReplaysItsIndex)
    {
        if(!haveSolutionsWithUids(3))
            GTEST_SKIP() << "the heuristic offers too few solutions with a UID for this problem";
        if(m_stamp.empty())
            GTEST_SKIP() << "this build reports no revision to write";

        ASSERT_TRUE(writeTuningFile(m_path,
                                    m_stamp,
                                    {{m_identities[1].index,
                                      std::nullopt,
                                      "f16_r,f16_r,f16_r,f32_r",
                                      uidText(m_identities[2].uid)}}));
        useTuningFile();

        int selected = -1;
        ASSERT_TRUE(runGemm(&selected));
        EXPECT_EQ(selected, m_identities[1].index) << "the UID overrode an unnamed row's index";
    }

    // ...and its UID is used only once the index names nothing.
    TEST_F(TuningCache_pre_checkin, UnnamedEntryWhoseIndexIsGoneFollowsItsUid)
    {
        if(!haveSolutionsWithUids(2))
            GTEST_SKIP() << "the heuristic offers too few solutions with a UID for this problem";
        if(m_stamp.empty())
            GTEST_SKIP() << "this build reports no revision to write";

        ASSERT_TRUE(writeTuningFile(
            m_path,
            m_stamp,
            {{0x7fffffff, std::nullopt, "f16_r,f16_r,f16_r,f32_r", uidText(m_identities[1].uid)}}));
        useTuningFile();

        int selected = -1;
        ASSERT_TRUE(runGemm(&selected));
        EXPECT_EQ(selected, m_identities[1].index);
    }

    // Legacy rows are matched without the device, but the device a row records
    // orders the rows for one problem: this device first, then rows that record
    // none, then rows tuned on another device.
    TEST_F(TuningCache_pre_checkin, LegacyEntryForThisDeviceIsPreferred)
    {
        if(!haveSolutions(4))
            GTEST_SKIP() << "the heuristic offers fewer than four solutions for this problem";

        int             device = 0;
        hipDeviceProp_t props{};
        ASSERT_EQ(hipGetDevice(&device), hipSuccess);
        ASSERT_EQ(hipGetDeviceProperties(&props, device), hipSuccess);
        const std::string arch(props.gcnArchName);
        const int         cus = props.multiProcessorCount;

        auto deviceRow = [](const Identity& named, const std::string& rowArch, int rowCus) {
            const auto [header, value] = rowLines({named.index, named.kernelName});
            return header + ",gcnArchName,CUs\n" + value + "," + rowArch + ","
                   + std::to_string(rowCus) + "\n";
        };
        auto plainRow = [](const Identity& named) {
            const auto [header, value] = rowLines({named.index, named.kernelName});
            return header + "\n" + value + "\n";
        };

        const std::string otherDevice = deviceRow(m_identities[3], arch, cus + 1);
        const std::string noDevice    = plainRow(m_identities[2]);
        const std::string thisDevice  = deviceRow(m_identities[1], arch, cus);

        ASSERT_TRUE(writeRawTuningFile(m_path, m_stamp, otherDevice + noDevice + thisDevice));
        useTuningFile();
        int selected = -1;
        ASSERT_TRUE(runGemm(&selected));
        EXPECT_EQ(selected, m_identities[1].index) << "a row for this device was not preferred";

        ASSERT_TRUE(writeRawTuningFile(m_path, m_stamp, otherDevice + noDevice));
        useTuningFile();
        ASSERT_TRUE(runGemm(&selected));
        EXPECT_EQ(selected, m_identities[2].index)
            << "a row for another device came before one that records none";
    }

    // The device a legacy row is ranked for is the handle's, where the problem
    // runs, not the thread's current device. Each device is given its own
    // identity, since two devices of one model record the same one.
    TEST_F(TuningCache_pre_checkin, LegacyEntryIsRankedForTheHandlesDevice)
    {
        int deviceCount = 0;
        ASSERT_EQ(hipGetDeviceCount(&deviceCount), hipSuccess);
        if(deviceCount < 2)
            GTEST_SKIP() << "A second GPU is required";
        if(!haveSolutions(4))
            GTEST_SKIP() << "the heuristic offers fewer than four solutions for this problem";

        int originalDevice = 0;
        ASSERT_EQ(hipGetDevice(&originalDevice), hipSuccess);
        struct Restore
        {
            int device;
            ~Restore()
            {
                rocblaslt_testing_set_device_identity_for_test(nullptr);
                static_cast<void>(hipSetDevice(device));
            }
        } restore{originalDevice};
        rocblaslt_testing_set_device_identity_for_test(fakeDeviceIdentity);

        auto deviceRow = [](const Identity& named, int device) {
            const auto [header, value] = rowLines({named.index, named.kernelName});
            return header + ",gcnArchName,CUs\n" + value + ",gfxtest-device"
                   + std::to_string(device) + "," + std::to_string(1000 + device) + "\n";
        };
        ASSERT_TRUE(writeRawTuningFile(
            m_path, m_stamp, deviceRow(m_identities[3], 0) + deviceRow(m_identities[1], 1)));
        useTuningFile();

        int selected = -1;
        ASSERT_TRUE(heuristicIndexFromAnotherDevice(1, 0, &selected));
        EXPECT_EQ(selected, m_identities[1].index)
            << "a handle on device 1 took the row of the thread's device 0";
        ASSERT_TRUE(heuristicIndexFromAnotherDevice(0, 1, &selected));
        EXPECT_EQ(selected, m_identities[3].index)
            << "a handle on device 0 took the row of the thread's device 1";
    }

    // A file with no version line vouches for no build, including one built
    // outside a git checkout, which has no revision of its own.
    TEST_F(TuningCache_pre_checkin, UnnamedEntryWithoutAVersionLineIsIgnored)
    {
        if(!haveSolutions(2))
            GTEST_SKIP() << "the heuristic offers one solution for this problem";

        ASSERT_TRUE(writeTuningFile(m_path, "", {{m_identities[1].index, std::nullopt}}));
        useTuningFile();

        int selected = -1;
        ASSERT_TRUE(runGemm(&selected));
        EXPECT_EQ(selected, m_identities[0].index);
    }

    // A row cut short, as an interrupted append can leave the file's last one,
    // is dropped rather than read as a row that records no name, whose index
    // would be trusted on the version line alone. The cut can fall on either
    // side of the comma before the name.
    TEST_F(TuningCache_pre_checkin, TruncatedNamedEntryIsIgnored)
    {
        if(!haveSolutions(2))
            GTEST_SKIP() << "the heuristic offers one solution for this problem";
        if(m_stamp.empty())
            GTEST_SKIP() << "this build reports no revision to write";

        const auto& recorded = m_identities[1];
        const auto  header   = rowLines({recorded.index, recorded.kernelName}).first;
        const auto  unnamed  = rowLines({recorded.index, std::nullopt}).second;
        for(const auto& cut : {unnamed, unnamed + ","})
        {
            ASSERT_TRUE(writeRawTuningFile(m_path, m_stamp, header + "\n" + cut));
            useTuningFile();

            int selected = -1;
            ASSERT_TRUE(runGemm(&selected));
            EXPECT_EQ(selected, m_identities[0].index) << "row: " << cut;
        }
    }

    // The C++ extension API applies the same per-row rule as the C API.
    TEST_F(TuningCache_pre_checkin, ExtApiIgnoresUnnamedEntryFromAnotherBuild)
    {
        if(!haveSolutions(2))
            GTEST_SKIP() << "the heuristic offers one solution for this problem";

        ASSERT_TRUE(
            writeTuningFile(m_path, "not-this-build", {{m_identities[1].index, std::nullopt}}));
        useTuningFile();

        int selected = -1;
        ASSERT_TRUE(extHeuristicIndex(&selected));
        EXPECT_NE(selected, m_identities[1].index)
            << "the C++ API applied an unnamed row written by another build";
    }

    TEST_F(TuningCache_pre_checkin, ExtApiReplaysNamedEntry)
    {
        if(!haveSolutions(2))
            GTEST_SKIP() << "the heuristic offers one solution for this problem";

        const auto& recorded = m_identities[1];
        ASSERT_TRUE(
            writeTuningFile(m_path, "not-this-build", {{recorded.index, recorded.kernelName}}));
        useTuningFile();

        int selected = -1;
        ASSERT_TRUE(extHeuristicIndex(&selected));
        EXPECT_EQ(selected, recorded.index);
    }

    // An XF32 problem whose entry cannot run, as XF32 or as the FP32 fallback,
    // is still XF32 when default selection takes over.
    TEST_F(TuningCache_pre_checkin, ExtApiXf32ProblemStaysXf32AfterAnUnusableEntry)
    {
        if(!haveSolutions(1))
            GTEST_SKIP() << "the heuristic offers no solution for this problem";

        int xf32Default = -1;
        int fp32Default = -1;
        ASSERT_TRUE(extHeuristicIndex(&xf32Default, HIP_R_32F, HIPBLAS_COMPUTE_32F_FAST_TF32));
        ASSERT_TRUE(extHeuristicIndex(&fp32Default, HIP_R_32F, HIPBLAS_COMPUTE_32F));
        if(xf32Default == fp32Default)
            GTEST_SKIP() << "default selection picks the same solution for XF32 and FP32";

        // An fp16 solution: its index still names its kernel, so it passes the
        // name check, but an fp32 problem cannot run it.
        const auto& fp16 = m_identities[0];
        ASSERT_TRUE(writeTuningFile(
            m_path, m_stamp, {{fp16.index, fp16.kernelName, "f32_r,f32_r,f32_r,xf32_r"}}));
        useTuningFile();

        int selected = -1;
        ASSERT_TRUE(extHeuristicIndex(&selected, HIP_R_32F, HIPBLAS_COMPUTE_32F_FAST_TF32));
        EXPECT_EQ(selected, xf32Default);
    }

    // Tuning file rows describe single GEMMs. A grouped GEMM whose groups match
    // a row still uses default selection.
    TEST_F(TuningCache_pre_checkin, GroupedGemmUsesDefaultSelection)
    {
        if(!haveSolutions(2))
            GTEST_SKIP() << "the heuristic offers one solution for this problem";

        int defaultIndex = -1;
        if(!groupedHeuristicIndex(&defaultIndex))
            GTEST_SKIP() << "the heuristic offers no grouped GEMM solution for this problem";

        const auto& recorded = m_identities[1];
        ASSERT_TRUE(writeTuningFile(m_path, m_stamp, {{recorded.index, recorded.kernelName}}));
        useTuningFile();

        int selected = -1;
        ASSERT_TRUE(groupedHeuristicIndex(&selected));
        EXPECT_EQ(selected, defaultIndex);
    }

    // When the file satisfies a single-algo request, the heuristic's own search
    // is skipped; the returned count must still be exactly one.
    TEST_F(TuningCache_pre_checkin, SingleAlgoRequestServedByTheFileReturnsOne)
    {
        if(!haveSolutions(2))
            GTEST_SKIP() << "the heuristic offers one solution for this problem";

        const auto& recorded = m_identities[1];
        ASSERT_TRUE(writeTuningFile(m_path, m_stamp, {{recorded.index, recorded.kernelName}}));
        useTuningFile();

        int selected = -1;
        int returned = -1;
        ASSERT_TRUE(runGemm(&selected, 1, &returned));
        EXPECT_EQ(selected, recorded.index);
        EXPECT_EQ(returned, 1);
    }

    // A file that is not there yet when the first query looks for it is read
    // once it appears.
    TEST_F(TuningCache_pre_checkin, FileCreatedAfterTheFirstQueryIsRead)
    {
        if(!haveSolutions(2))
            GTEST_SKIP() << "the heuristic offers one solution for this problem";

        useTuningFile();

        int selected = -1;
        ASSERT_TRUE(runGemm(&selected));
        EXPECT_EQ(selected, m_identities[0].index);

        const auto& recorded = m_identities[1];
        ASSERT_TRUE(writeTuningFile(m_path, m_stamp, {{recorded.index, recorded.kernelName}}));

        ASSERT_TRUE(runGemm(&selected));
        EXPECT_EQ(selected, recorded.index);
    }

    // Cache mode replays a named row through the heuristic, on both APIs.
    TEST_F(TuningCache_pre_checkin, CacheModeReplaysANamedRow)
    {
        if(!haveSolutions(2))
            GTEST_SKIP() << "the heuristic offers one solution for this problem";

        const auto& recorded = m_identities[1];
        ASSERT_TRUE(writeTuningFile(m_path, m_stamp, {{recorded.index, recorded.kernelName}}));
        useCache(m_path);

        int selected = -1;
        ASSERT_TRUE(runGemm(&selected));
        EXPECT_EQ(selected, recorded.index);

        const auto c = counters();
        EXPECT_EQ(c.loaded, 1u);
        EXPECT_EQ(c.hits, 1u) << "the matmul with the heuristic's algo was counted again";

        int extSelected = -1;
        ASSERT_TRUE(extHeuristicIndex(&extSelected));
        EXPECT_EQ(extSelected, recorded.index);
    }

    // A cache file that is not there yet when the first query looks for it is
    // read once it appears.
    TEST_F(TuningCache_pre_checkin, CacheModeReadsAFileCreatedAfterTheFirstQuery)
    {
        if(!haveSolutions(2))
            GTEST_SKIP() << "the heuristic offers one solution for this problem";

        useCache(m_path);

        int selected = -1;
        ASSERT_TRUE(runGemm(&selected));
        EXPECT_EQ(selected, m_identities[0].index);

        const auto& recorded = m_identities[1];
        ASSERT_TRUE(writeTuningFile(m_path, m_stamp, {{recorded.index, recorded.kernelName}}));

        ASSERT_TRUE(runGemm(&selected));
        EXPECT_EQ(selected, recorded.index);
        EXPECT_EQ(counters().loaded, 1u);
    }

    // A mode with nowhere to read from does nothing, and does not fall back to
    // the override file.
    TEST_F(TuningCache_pre_checkin, CacheModeWithoutPathIsInert)
    {
        if(!haveSolutions(2))
            GTEST_SKIP() << "the heuristic offers one solution for this problem";

        ASSERT_TRUE(writeTuningFile(
            m_path, m_stamp, {{m_identities[1].index, m_identities[1].kernelName}}));
        hipblaslt_clients::setEnv("HIPBLASLT_TUNING_OVERRIDE_FILE", m_path.c_str(), 1);
        useCache("");

        int selected = -1;
        ASSERT_TRUE(runGemm(&selected));
        EXPECT_EQ(selected, m_identities[0].index);
        EXPECT_EQ(counters().hits, 0u);
    }

    // With a tuning mode set only the cache is consulted, never the override
    // file.
    TEST_F(TuningCache_pre_checkin, CacheModeIgnoresTheOverrideFile)
    {
        if(!haveSolutions(2))
            GTEST_SKIP() << "the heuristic offers one solution for this problem";

        ASSERT_TRUE(writeTuningFile(
            m_path, m_stamp, {{m_identities[1].index, m_identities[1].kernelName}}));
        hipblaslt_clients::setEnv("HIPBLASLT_TUNING_OVERRIDE_FILE", m_path.c_str(), 1);
        useCache(m_path + ".absent");

        int selected = -1;
        ASSERT_TRUE(runGemm(&selected));
        EXPECT_EQ(selected, m_identities[0].index);
        EXPECT_EQ(counters().loaded, 0u);
    }

    TEST_F(TuningCache_pre_checkin, CachedEntryWhoseNameNoLongerMatchesIsRejected)
    {
        if(!haveSolutions(2))
            GTEST_SKIP() << "the heuristic offers one solution for this problem";

        ASSERT_TRUE(writeTuningFile(
            m_path, m_stamp, {{m_identities[1].index, std::string("NotARealKernel")}}));
        useCache(m_path);

        int selected = -1;
        ASSERT_TRUE(runGemm(&selected));
        EXPECT_EQ(selected, m_identities[0].index);

        const auto c = counters();
        EXPECT_EQ(c.invalidated, 1u);
        EXPECT_EQ(c.misses, 1u);
        EXPECT_EQ(c.hits, 0u);
    }

    // The heuristic lookup and the execution path both meet a stale row, and it
    // is still one rejected entry.
    TEST_F(TuningCache_pre_checkin, StaleEntryIsCountedAsOneInvalidation)
    {
        if(!haveSolutions(2))
            GTEST_SKIP() << "the heuristic offers one solution for this problem";

        ASSERT_TRUE(writeTuningFile(
            m_path, m_stamp, {{m_identities[1].index, std::string("NotARealKernel")}}));
        useCache(m_path);

        int selected = -1;
        int launched = -1;
        ASSERT_TRUE(runGemm(&selected));
        ASSERT_TRUE(launchGemm(AlgoFrom::Null, -1, &launched));
        EXPECT_EQ(counters().invalidated, 1u);
    }

    // Distinct stored identities can share an index; count each rejected one
    // once, including when both heuristic APIs and direct replay meet it again.
    TEST_F(TuningCache_pre_checkin, DistinctStaleRowsSharingAnIndexAreCountedSeparately)
    {
        if(!haveSolutions(2))
            GTEST_SKIP() << "the heuristic offers one solution for this problem";
        const auto index = m_identities[1].index;
        ASSERT_TRUE(writeTuningFile(m_path,
                                    m_stamp,
                                    {{index, std::string("StaleKernelOne")},
                                     {index, std::string("StaleKernelTwo")},
                                     {index, std::string("StaleKernelOne")}}));
        useCache(m_path);
        for(int call = 0; call < 2; ++call)
        {
            SCOPED_TRACE(call);
            int selected = -1;
            int launched = -1;
            ASSERT_TRUE(runGemm(&selected));
            ASSERT_TRUE(extHeuristicIndex(&selected));
            ASSERT_TRUE(launchGemm(AlgoFrom::Null, -1, &launched, true));
            EXPECT_EQ(counters().loaded, 2u);
            EXPECT_EQ(counters().invalidated, 2u);
        }
    }

    // A caller that passes an algo gets that algo, whatever the cache holds.
    TEST_F(TuningCache_pre_checkin, ExplicitAlgoLaunchesAsGivenInCacheMode)
    {
        if(!haveSolutions(2))
            GTEST_SKIP() << "the heuristic offers one solution for this problem";

        const auto& given  = m_identities[0];
        const auto& cached = m_identities[1];
        ASSERT_TRUE(writeTuningFile(m_path, m_stamp, {{cached.index, cached.kernelName}}));
        useCache(m_path);

        int launched = -1;
        ASSERT_TRUE(launchGemm(AlgoFrom::Index, given.index, &launched));
        EXPECT_EQ(launched, given.index) << "the cache replaced the caller's algo";
        EXPECT_EQ(counters().hits, 0u) << "a hit was counted for a launch the cache did not choose";
    }

    // A matmul given no algo leaves the choice to the library, so a usable
    // entry is what it launches, and it computes the right result.
    TEST_F(TuningCache_pre_checkin, NullAlgoLaunchesTheCachedKernel)
    {
        if(!haveSolutions(2))
            GTEST_SKIP() << "the heuristic offers one solution for this problem";

        const auto& cached = m_identities[1];
        ASSERT_TRUE(writeTuningFile(m_path, m_stamp, {{cached.index, cached.kernelName}}));
        useCache(m_path);

        int launched = -1;
        ASSERT_TRUE(launchGemm(AlgoFrom::Null, -1, &launched, true));
        EXPECT_EQ(launched, cached.index) << "a matmul with no algo ignored the cached entry";
        EXPECT_EQ(counters().hits, 1u);
    }

    // With no usable entry a null algo still runs, on default selection's pick,
    // and the lookup counts as the fallback it is.
    TEST_F(TuningCache_pre_checkin, NullAlgoWithoutAnEntryLaunchesDefaultSelection)
    {
        if(!haveSolutions(1))
            GTEST_SKIP() << "the heuristic offers no solution for this problem";

        useCache(m_path);

        int launched = -1;
        ASSERT_TRUE(launchGemm(AlgoFrom::Null, -1, &launched, true));
        EXPECT_EQ(launched, m_identities[0].index);

        const auto c = counters();
        EXPECT_EQ(c.hits, 0u);
        EXPECT_EQ(c.misses, 1u);
    }

    // An entry whose name holds but whose solution cannot run the call falls
    // back, and the support check leaves nothing behind for the launch that
    // default selection then makes.
    TEST_F(TuningCache_pre_checkin, NullAlgoFallsBackFromAnEntryThatCannotRunTheCall)
    {
        if(!haveSolutions(1))
            GTEST_SKIP() << "the heuristic offers no solution for this problem";

        // An fp32 solution recorded for the fp16 problem: its index still
        // names its kernel, but it cannot run fp16 data.
        int fp32 = -1;
        ASSERT_TRUE(extHeuristicIndex(&fp32, HIP_R_32F, HIPBLAS_COMPUTE_32F));
        const auto fp32Name = kernelNameOf(fp32);
        ASSERT_FALSE(fp32Name.empty());
        ASSERT_TRUE(writeTuningFile(m_path, m_stamp, {{fp32, fp32Name}}));
        useCache(m_path);

        for(int call = 0; call < 2; call++)
        {
            SCOPED_TRACE(call);
            int launched = -1;
            ASSERT_TRUE(launchGemm(AlgoFrom::Null, -1, &launched, true));
            EXPECT_EQ(launched, m_identities[0].index);
        }

        const auto c = counters();
        EXPECT_EQ(c.hits, 0u);
        EXPECT_EQ(c.misses, 2u);
        EXPECT_EQ(c.invalidated, 0u);
    }

    // Replay keeps which entries still name their kernels per shape, so an
    // entry loaded after a shape has fallen back must still be found.
    TEST_F(TuningCache_pre_checkin, NullAlgoReplaysAnEntryLoadedAfterItsShapeFellBack)
    {
        if(!haveSolutions(2))
            GTEST_SKIP() << "the heuristic offers one solution for this problem";

        useCache(m_path);

        int launched = -1;
        ASSERT_TRUE(launchGemm(AlgoFrom::Null, -1, &launched));
        EXPECT_EQ(launched, m_identities[0].index);

        // The heuristic looks for the file on every query, so this one loads it.
        const auto& recorded = m_identities[1];
        ASSERT_TRUE(writeTuningFile(m_path, m_stamp, {{recorded.index, recorded.kernelName}}));
        int selected = -1;
        ASSERT_TRUE(runGemm(&selected));
        ASSERT_EQ(selected, recorded.index);

        ASSERT_TRUE(launchGemm(AlgoFrom::Null, -1, &launched, true));
        EXPECT_EQ(launched, recorded.index);
    }

    // Replay looks for a missing file at most once a second rather than on
    // every call, but it does look again.
    TEST_F(TuningCache_pre_checkin, NullAlgoFindsAFileCreatedAfterItsFirstLook)
    {
        if(!haveSolutions(2))
            GTEST_SKIP() << "the heuristic offers one solution for this problem";

        useCache(m_path);

        int launched = -1;
        ASSERT_TRUE(launchGemm(AlgoFrom::Null, -1, &launched));
        EXPECT_EQ(launched, m_identities[0].index);

        const auto& recorded = m_identities[1];
        ASSERT_TRUE(writeTuningFile(m_path, m_stamp, {{recorded.index, recorded.kernelName}}));
        std::this_thread::sleep_for(std::chrono::milliseconds(1100));

        ASSERT_TRUE(launchGemm(AlgoFrom::Null, -1, &launched));
        EXPECT_EQ(launched, recorded.index);
        EXPECT_EQ(counters().loaded, 1u);
    }

    // A cache that served nothing must not read like a process that asked
    // nothing.
    TEST_F(TuningCache_pre_checkin, ShapesThatMissAnEmptyCacheAreStillCounted)
    {
        useCache(m_path);

        int selected = -1;
        ASSERT_TRUE(runGemm(&selected));

        const auto c = counters();
        EXPECT_EQ(c.shapes, 1u);
        EXPECT_EQ(c.matched, 0u);
        EXPECT_EQ(c.fellback, 1u);
    }

    // The summary is read against loaded=N, so it counts problems rather than
    // lookups.
    TEST_F(TuningCache_pre_checkin, LookupTallyCountsShapesNotCalls)
    {
        if(!haveSolutions(2))
            GTEST_SKIP() << "the heuristic offers one solution for this problem";

        ASSERT_TRUE(writeTuningFile(
            m_path, m_stamp, {{m_identities[1].index, m_identities[1].kernelName}}));
        useCache(m_path);

        for(int i = 0; i < 4; i++)
        {
            int selected = -1;
            ASSERT_TRUE(runGemm(&selected));
        }

        const auto c = counters();
        EXPECT_EQ(c.shapes, 1u);
        EXPECT_EQ(c.matched, 1u);
        EXPECT_EQ(c.fellback, 0u);
    }

    // The first lookup says what mode is on and what loaded, without any log
    // level set, and names an override file it is ignoring.
    TEST_F(TuningCache_pre_checkin, StartupLineReportsWhatLoaded)
    {
        if(!haveSolutions(2))
            GTEST_SKIP() << "the heuristic offers one solution for this problem";
        if(!loggingEnvIsClean())
            GTEST_SKIP() << "external logging environment redirects tuning output";

        ASSERT_TRUE(writeTuningFile(
            m_path, m_stamp, {{m_identities[1].index, m_identities[1].kernelName}}));
        useCache(m_path);

        std::string loaded;
        {
            CerrCapture capture;
            int         selected = -1;
            ASSERT_TRUE(runGemm(&selected));
            loaded = capture.str();
        }
        EXPECT_NE(loaded.find("tuning-cache: mode=cache path=" + m_path + " load=ok loaded=1"),
                  std::string::npos)
            << loaded;

        hipblaslt_clients::setEnv("HIPBLASLT_TUNING_OVERRIDE_FILE", m_path.c_str(), 1);
        useCache(m_path + ".absent");

        std::string missing;
        {
            CerrCapture capture;
            int         selected = -1;
            ASSERT_TRUE(runGemm(&selected));
            missing = capture.str();
        }
        EXPECT_NE(missing.find("load=not-found loaded=0"), std::string::npos) << missing;
        EXPECT_NE(missing.find("ignoring HIPBLASLT_TUNING_OVERRIDE_FILE"), std::string::npos)
            << missing;
    }

    // Replay is the steady state, so it must be silent per call.
    TEST_F(TuningCache_pre_checkin, RepeatedCacheHitsAddNoOutput)
    {
        if(!haveSolutions(2))
            GTEST_SKIP() << "the heuristic offers one solution for this problem";
        if(!loggingEnvIsClean())
            GTEST_SKIP() << "external logging environment redirects tuning output";

        ASSERT_TRUE(writeTuningFile(
            m_path, m_stamp, {{m_identities[1].index, m_identities[1].kernelName}}));
        useCache(m_path);

        {
            CerrCapture capture;
            int         selected = -1;
            ASSERT_TRUE(runGemm(&selected));
        }

        std::string later;
        {
            CerrCapture capture;
            int         selected = -1;
            int         launched = -1;
            ASSERT_TRUE(runGemm(&selected));
            ASSERT_TRUE(launchGemm(AlgoFrom::Null, -1, &launched));
            later = capture.str();
        }
        EXPECT_EQ(later, "");
    }

    // With no tuning mode set, the override file behaves as it always has and
    // prints no tuning notices.
    TEST_F(TuningCache_pre_checkin, OverrideFilePrintsNoTuningNotices)
    {
        if(!haveSolutions(2))
            GTEST_SKIP() << "the heuristic offers one solution for this problem";
        if(!loggingEnvIsClean())
            GTEST_SKIP() << "external logging environment redirects tuning output";

        ASSERT_TRUE(writeTuningFile(
            m_path, m_stamp, {{m_identities[1].index, m_identities[1].kernelName}}));
        useTuningFile();

        std::string out;
        int         selected = -1;
        {
            CerrCapture capture;
            ASSERT_TRUE(runGemm(&selected));
            out = capture.str();
        }
        ASSERT_EQ(selected, m_identities[1].index) << "the override file was not consulted";
        EXPECT_EQ(out.find("tuning-cache:"), std::string::npos) << out;
    }

    // A direct matmul must explain a missing path even without a heuristic query.
    TEST_F(TuningCache_pre_checkin, NullAlgoWithoutPathReportsWhyCacheIsInert)
    {
        if(!loggingEnvIsClean())
            GTEST_SKIP() << "external logging environment redirects tuning output";
        useCache("");
        std::string output;
        {
            CerrCapture capture;
            int         launched = -1;
            ASSERT_TRUE(launchGemm(AlgoFrom::Null, -1, &launched, true));
            output = capture.str();
        }
        EXPECT_NE(output.find("load=no-path"), std::string::npos) << output;
    }

    // The logger reads its environment once, during the test binary's startup,
    // so the fresh process inherits info logging from this one; it then checks
    // both replay and empty-cache paths share the event latch.
    TEST(TuningCacheDiagnostics, pre_checkin_DirectAndEmptyLookupsLogOnceAtInfoLevel)
    {
        std::vector<std::pair<std::string, std::optional<std::string>>> savedEnv;
        for(const char* name : {"HIPBLASLT_LOG_LEVEL", "HIPBLASLT_LOG_MASK", "HIPBLASLT_LOG_FILE"})
        {
            const char* value = getenv(name);
            savedEnv.emplace_back(name, value ? std::optional<std::string>(value) : std::nullopt);
            hipblaslt_clients::unsetEnv(name);
        }
        hipblaslt_clients::setEnv("HIPBLASLT_LOG_LEVEL", "4", 1);

        GTEST_FLAG_SET(death_test_style, "threadsafe");
        EXPECT_EXIT(
            {
                hipblaslt_clients::unsetEnv("HIPBLASLT_TUNING_MODE");
                hipblaslt_clients::unsetEnv("HIPBLASLT_TUNING_CACHE_PATH");
                hipblaslt_clients::unsetEnv("HIPBLASLT_TUNING_OVERRIDE_FILE");
                hipblaslt_tuning_reset_for_test();
                const auto identities = candidateIdentities(8);
                if(identities.empty())
                    std::exit(2);
                const auto path = tempTuningPath("direct_info");
                if(!writeTuningFile(
                       path, buildStamp(), {{identities[0].index, identities[0].kernelName}}))
                    std::exit(3);
                hipblaslt_clients::setEnv("HIPBLASLT_TUNING_MODE", "cache", 1);
                hipblaslt_clients::setEnv("HIPBLASLT_TUNING_CACHE_PATH", path.c_str(), 1);
                hipblaslt_tuning_reset_for_test();
                bool        ok = true;
                std::string first;
                std::string later;
                std::string empty;
                int         launched = -1;
                {
                    CerrCapture capture;
                    ok = launchGemm(AlgoFrom::Null, -1, &launched, true)
                         && launched == identities[0].index;
                    first = capture.str();
                }
                {
                    CerrCapture capture;
                    ok    = launchGemm(AlgoFrom::Null, -1, &launched) && ok;
                    later = capture.str();
                }
                ok = ok && first.find("tuning-cache: cache-hit index=") != std::string::npos
                     && later.find("tuning-cache: cache-hit") == std::string::npos;
                if(!writeRawTuningFile(path, buildStamp(), ""))
                    std::exit(4);
                hipblaslt_tuning_reset_for_test();
                {
                    CerrCapture capture;
                    int         selected = -1;
                    ok                   = runGemm(&selected) && extHeuristicIndex(&selected) && ok;
                    empty                = capture.str();
                }
                const auto miss = empty.find("tuning-cache: cache-miss");
                ok = ok && miss != std::string::npos
                     && empty.find("tuning-cache: cache-miss", miss + 1) == std::string::npos;
                std::remove(path.c_str());
                std::exit(ok ? 0 : 5);
            },
            ::testing::ExitedWithCode(0),
            "tuning-cache: summary");

        for(const auto& [name, value] : savedEnv)
        {
            if(value)
                hipblaslt_clients::setEnv(name.c_str(), value->c_str(), 1);
            else
                hipblaslt_clients::unsetEnv(name.c_str());
        }
    }

    // The top heuristic result through the C API with StreamK AUTO.
    bool autoModeHeuristic(hipblasLtMatmulHeuristicResult_t* result)
    {
        hipblasLtHandle_t handle = nullptr;
        if(hipblasLtCreate(&handle) != HIPBLAS_STATUS_SUCCESS)
            return false;
        bool ok = false;
        {
            Problem problem;
            int     returned = 0;
            ok               = problem.create(HIPBLASLT_STREAMK_TILE_SCHEDULING_AUTO)
                 && hipblasLtMatmulAlgoGetHeuristic(handle,
                                                    problem.desc,
                                                    problem.layoutA,
                                                    problem.layoutB,
                                                    problem.layoutC,
                                                    problem.layoutC,
                                                    problem.pref,
                                                    1,
                                                    result,
                                                    &returned)
                        == HIPBLAS_STATUS_SUCCESS
                 && returned > 0;
        }
        hipblasLtDestroy(handle);
        return ok;
    }

    // In adaptive mode a heuristic result is tagged for launch-time
    // re-selection, but not one the tuning file supplied: the file's choice
    // is launched as recorded.
    TEST_F(TuningCache_pre_checkin, FileEntryIsNotAdaptiveTagged)
    {
        if(!rocblaslt::adaptive_sm::Config::fromEnv().enabled)
            GTEST_SKIP() << "adaptive mode is off";
        if(!haveSolutions(2))
            GTEST_SKIP() << "the heuristic offers one solution for this problem";

        uint32_t                         hint = 0;
        hipblasLtMatmulHeuristicResult_t r{};
        ASSERT_TRUE(autoModeHeuristic(&r));
        ASSERT_TRUE(rocblaslt::adaptive_sm::algoTag(r.algo.data, &hint));

        const auto& recorded = m_identities[1];
        ASSERT_TRUE(writeTuningFile(m_path, m_stamp, {{recorded.index, recorded.kernelName}}));
        useTuningFile();

        r = {};
        ASSERT_TRUE(autoModeHeuristic(&r));
        EXPECT_EQ(hipblaslt_ext::getIndexFromAlgo(r.algo), recorded.index);
        EXPECT_FALSE(rocblaslt::adaptive_sm::algoTag(r.algo.data, &hint));
    }
} // namespace
