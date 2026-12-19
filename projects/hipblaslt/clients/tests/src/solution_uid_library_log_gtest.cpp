// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// The bench and profile logs of an extension-API GEMM name the solution that ran
// by its SolutionUID.

#include "client_process.hpp"
#include "hipblaslt_parse_data.hpp"
#include "scoped_env.hpp"
#include "solution_uid.hpp"

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt-ext.hpp>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iterator>
#include <optional>
#include <sstream>
#include <string>
#include <system_error>
#include <vector>

extern "C" void hipblaslt_tuning_reset_for_test();

namespace
{
    using test_env::ScopedEnv;

    /// What the algo the GEMM runs stores in its UID bytes.
    enum class StoredUid
    {
        Kept, ///< The UID the heuristic stored.
        Dropped, ///< None: the present bit is clear and bytes 8-15 hold garbage.
        Foreign, ///< The UID of the heuristic's second solution.
    };

    /**
     * Write a UID into an algo's UID bytes and mark it present, or drop it.
     *
     * Args:
     *     algo: The algo to change.
     *     uid: The UID to store, or 0 to drop the stored one and fill bytes 8-15
     *         with 0xA5, as an algo from an earlier build can have them.
     *
     * Returns:
     *     void.
     *
     * Raises:
     *     None.
     */
    void storeUid(hipblasLtMatmulAlgo_t& algo, uint64_t uid)
    {
        constexpr uint8_t c_uidPresent = 0x2;
        if(uid == 0)
        {
            algo.data[4] &= uint8_t(~c_uidPresent);
            std::memset(algo.data + 8, 0xA5, 8);
            return;
        }
        algo.data[4] |= c_uidPresent;
        std::memcpy(algo.data + 8, &uid, sizeof(uid));
    }

    // Sets up one f16 GEMM and asks the heuristic for a solution. With `run`, also
    // runs the GEMM with it, its UID bytes changed as `stored` says. Sets `uid` to
    // that solution's SolutionUID and `index` to its index, and returns false when
    // a HIP or hipBLASLt call fails, or `stored` is Foreign and the heuristic has
    // no second solution with another UID.
    bool gemmSolutionUid(bool      run,
                         uint64_t& uid,
                         StoredUid stored = StoredUid::Kept,
                         int*      index  = nullptr)
    {
        constexpr int64_t m = 256, n = 256, k = 256;
        constexpr size_t  workspaceBytes = 32 * 1024 * 1024;

        hipblasLtHandle_t handle = nullptr;
        if(hipblasLtCreate(&handle) != HIPBLAS_STATUS_SUCCESS)
            return false;

        void* a         = nullptr;
        void* b         = nullptr;
        void* c         = nullptr;
        void* workspace = nullptr;
        bool  ok = hipMalloc(&a, m * k * 2) == hipSuccess && hipMalloc(&b, k * n * 2) == hipSuccess
                  && hipMalloc(&c, m * n * 2) == hipSuccess
                  && hipMalloc(&workspace, workspaceBytes) == hipSuccess;
        if(ok)
        {
            float                       alpha = 1.f, beta = 0.f;
            hipblaslt_ext::Gemm         gemm(handle,
                                     HIPBLAS_OP_N,
                                     HIPBLAS_OP_N,
                                     HIP_R_16F,
                                     HIP_R_16F,
                                     HIP_R_16F,
                                     HIP_R_16F,
                                     HIPBLAS_COMPUTE_32F);
            hipblaslt_ext::GemmEpilogue epilogue;
            hipblaslt_ext::GemmInputs   inputs;
            inputs.setA(a);
            inputs.setB(b);
            inputs.setC(c);
            inputs.setD(c);
            inputs.setAlpha(&alpha);
            inputs.setBeta(&beta);
            gemm.setProblem(m, n, k, 1, epilogue, inputs);

            hipblaslt_ext::GemmPreference pref;
            pref.setMaxWorkspaceBytes(workspaceBytes);
            std::vector<hipblasLtMatmulHeuristicResult_t> results;
            const int requested = stored == StoredUid::Foreign ? 2 : 1;
            ok = gemm.algoGetHeuristic(requested, pref, results) == HIPBLAS_STATUS_SUCCESS
                 && int(results.size()) == requested;
            hipblasLtMatmulAlgo_t algo{};
            if(ok)
            {
                uid  = hipblaslt_ext::getUidFromAlgo(handle, results[0].algo);
                algo = results[0].algo;
                if(index)
                    *index = hipblaslt_ext::getIndexFromAlgo(algo);
                if(stored == StoredUid::Dropped)
                    storeUid(algo, 0);
                if(stored == StoredUid::Foreign)
                {
                    const uint64_t other = hipblaslt_ext::getUidFromAlgo(handle, results[1].algo);
                    ok                   = other != 0 && other != uid;
                    storeUid(algo, other);
                }
            }
            if(ok && run)
                ok = gemm.initialize(algo, workspace) == HIPBLAS_STATUS_SUCCESS
                     && gemm.run(nullptr) == HIPBLAS_STATUS_SUCCESS
                     && hipDeviceSynchronize() == hipSuccess;
        }

        static_cast<void>(hipFree(workspace));
        static_cast<void>(hipFree(c));
        static_cast<void>(hipFree(b));
        static_cast<void>(hipFree(a));
        hipblasLtDestroy(handle);
        return ok;
    }

    // Runs the GEMM with its UID bytes changed as `stored` says, then exits with 0
    // when its solution has a UID, 2 when it has none, and 1 on any failure.
    void runGemmAndExit(StoredUid stored = StoredUid::Kept)
    {
        uint64_t uid = 0;
        if(!gemmSolutionUid(true, uid, stored))
            std::exit(1);
        std::exit(uid != 0 ? 0 : 2);
    }

    /// A solution the C API heuristic returned.
    struct CApiSolution
    {
        int         index = -1;
        uint64_t    uid   = 0;
        std::string kernelName;
    };

    // As gemmSolutionUid, through hipblasLtMatmulAlgoGetHeuristic and, with `run`,
    // hipblasLtMatmul. The extension API writes no extended profile line for a
    // single GEMM; the C API does. Asks the heuristic for `count` solutions and
    // fills `solutions` with them, best first. The run passes the first one's
    // algo, or with `passAlgo` false no algo, so the library chooses.
    bool cApiGemm(bool                       run,
                  std::vector<CApiSolution>& solutions,
                  int                        count    = 1,
                  bool                       passAlgo = true)
    {
        constexpr int64_t  m = 256, n = 256, k = 256;
        constexpr uint64_t workspaceBytes = 32 * 1024 * 1024;

        hipblasLtHandle_t           handle    = nullptr;
        void*                       a         = nullptr;
        void*                       b         = nullptr;
        void*                       c         = nullptr;
        void*                       workspace = nullptr;
        hipblasLtMatmulDesc_t       matmul    = nullptr;
        hipblasLtMatrixLayout_t     la = nullptr, lb = nullptr, lc = nullptr;
        hipblasLtMatmulPreference_t pref = nullptr;
        // The parent calls this too, so every return releases what was created.
        struct Release
        {
            std::function<void()> release;
            ~Release()
            {
                release();
            }
        } releaseAll{[&] {
            if(pref)
                static_cast<void>(hipblasLtMatmulPreferenceDestroy(pref));
            for(auto layout : {lc, lb, la})
                if(layout)
                    static_cast<void>(hipblasLtMatrixLayoutDestroy(layout));
            if(matmul)
                static_cast<void>(hipblasLtMatmulDescDestroy(matmul));
            for(void* buffer : {workspace, c, b, a})
                static_cast<void>(hipFree(buffer));
            if(handle)
                static_cast<void>(hipblasLtDestroy(handle));
        }};

        if(hipblasLtCreate(&handle) != HIPBLAS_STATUS_SUCCESS)
            return false;

        if(hipMalloc(&a, m * k * 2) != hipSuccess || hipMalloc(&b, k * n * 2) != hipSuccess
           || hipMalloc(&c, m * n * 2) != hipSuccess
           || hipMalloc(&workspace, workspaceBytes) != hipSuccess)
            return false;

        if(hipblasLtMatmulDescCreate(&matmul, HIPBLAS_COMPUTE_32F, HIP_R_32F)
               != HIPBLAS_STATUS_SUCCESS
           || hipblasLtMatrixLayoutCreate(&la, HIP_R_16F, m, k, m) != HIPBLAS_STATUS_SUCCESS
           || hipblasLtMatrixLayoutCreate(&lb, HIP_R_16F, k, n, k) != HIPBLAS_STATUS_SUCCESS
           || hipblasLtMatrixLayoutCreate(&lc, HIP_R_16F, m, n, m) != HIPBLAS_STATUS_SUCCESS
           || hipblasLtMatmulPreferenceCreate(&pref) != HIPBLAS_STATUS_SUCCESS
           || hipblasLtMatmulPreferenceSetAttribute(pref,
                                                    HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                    &workspaceBytes,
                                                    sizeof(workspaceBytes))
                  != HIPBLAS_STATUS_SUCCESS)
            return false;

        std::vector<hipblasLtMatmulHeuristicResult_t> results(count);
        int                                           returned = 0;
        if(hipblasLtMatmulAlgoGetHeuristic(
               handle, matmul, la, lb, lc, lc, pref, count, results.data(), &returned)
               != HIPBLAS_STATUS_SUCCESS
           || returned == 0)
            return false;

        float alpha = 1.f, beta = 0.f;
        if(run
           && (hipblasLtMatmul(handle,
                               matmul,
                               &alpha,
                               a,
                               la,
                               b,
                               lb,
                               &beta,
                               c,
                               lc,
                               c,
                               lc,
                               passAlgo ? &results[0].algo : nullptr,
                               workspace,
                               workspaceBytes,
                               nullptr)
                   != HIPBLAS_STATUS_SUCCESS
               || hipDeviceSynchronize() != hipSuccess))
            return false;

        solutions.clear();
        for(int i = 0; i < returned; i++)
            solutions.push_back({hipblaslt_ext::getIndexFromAlgo(results[i].algo),
                                 hipblaslt_ext::getUidFromAlgo(handle, results[i].algo),
                                 hipblaslt_ext::getKernelNameFromAlgo(handle, results[i].algo)});
        return true;
    }

    // As cApiGemm for the heuristic's best solution, setting `uid` and `index` to its
    // UID and index.
    bool cApiGemmSolutionUid(bool run, uint64_t& uid, int* index = nullptr)
    {
        std::vector<CApiSolution> solutions;
        if(!cApiGemm(run, solutions))
            return false;
        uid = solutions[0].uid;
        if(index)
            *index = solutions[0].index;
        return true;
    }

    // As runGemmAndExit, through the C API.
    void runCApiGemmAndExit()
    {
        uint64_t uid = 0;
        if(!cApiGemmSolutionUid(true, uid))
            std::exit(1);
        std::exit(uid != 0 ? 0 : 2);
    }

    // Runs the C API GEMM with no algo, so the library chooses what launches, and
    // exits with 0, or 1 on any failure.
    void runCApiGemmWithoutAlgoAndExit()
    {
        std::vector<CApiSolution> solutions;
        std::exit(cApiGemm(true, solutions, 1, false) ? 0 : 1);
    }

    /**
     * A grouped GEMM of two 256x256x256 FP16 problems through the extension API,
     * with the heuristic's best grouped algo.
     *
     * Args:
     *     run: Whether to launch it.
     *     uid: Set to the UID the algo stores.
     *
     * Returns:
     *     Whether the heuristic found a grouped algo and, with `run`, the launch
     *     succeeded.
     *
     * Raises:
     *     None.
     */
    bool groupedGemm(bool run, uint64_t& uid)
    {
        constexpr int64_t  size           = 256;
        constexpr uint64_t workspaceBytes = 32 * 1024 * 1024;

        hipblasLtHandle_t  handle = nullptr;
        std::vector<void*> buffers(6, nullptr); // A, B, C, the two Ds, the workspace
        struct Release
        {
            std::function<void()> release;
            ~Release()
            {
                release();
            }
        } releaseAll{[&] {
            for(void* buffer : buffers)
                static_cast<void>(hipFree(buffer));
            if(handle)
                static_cast<void>(hipblasLtDestroy(handle));
        }};

        if(hipblasLtCreate(&handle) != HIPBLAS_STATUS_SUCCESS)
            return false;
        for(size_t i = 0; i < buffers.size(); i++)
            if(hipMalloc(&buffers[i], i + 1 < buffers.size() ? size * size * 2 : workspaceBytes)
               != hipSuccess)
                return false;

        float                                    alpha = 1.f, beta = 0.f;
        hipblaslt_ext::GroupedGemm               grouped(handle,
                                           HIPBLAS_OP_N,
                                           HIPBLAS_OP_N,
                                           HIP_R_16F,
                                           HIP_R_16F,
                                           HIP_R_16F,
                                           HIP_R_16F,
                                           HIPBLAS_COMPUTE_32F);
        std::vector<int64_t>                     sizes(2, size), batch(2, 1);
        std::vector<hipblaslt_ext::GemmEpilogue> epilogues(2);
        std::vector<hipblaslt_ext::GemmInputs>   inputs(2);
        for(size_t i = 0; i < inputs.size(); i++)
        {
            inputs[i].setA(buffers[0]);
            inputs[i].setB(buffers[1]);
            inputs[i].setC(buffers[2]);
            inputs[i].setD(buffers[3 + i]);
            inputs[i].setAlpha(&alpha);
            inputs[i].setBeta(&beta);
        }
        if(grouped.setProblem(sizes, sizes, sizes, batch, epilogues, inputs)
           != HIPBLAS_STATUS_SUCCESS)
            return false;
        grouped.setMaxWorkspaceBytes(workspaceBytes);

        hipblaslt_ext::GemmPreference pref;
        pref.setMaxWorkspaceBytes(workspaceBytes);
        std::vector<hipblasLtMatmulHeuristicResult_t> results;
        if(grouped.algoGetHeuristic(1, pref, results) != HIPBLAS_STATUS_SUCCESS || results.empty())
            return false;
        uid = hipblaslt_ext::getUidFromAlgo(handle, results[0].algo);
        return !run
               || (grouped.initialize(results[0].algo, buffers[5], false) == HIPBLAS_STATUS_SUCCESS
                   && grouped.run(nullptr) == HIPBLAS_STATUS_SUCCESS
                   && hipDeviceSynchronize() == hipSuccess);
    }

    // Runs the grouped GEMM and exits with 0, or 1 on any failure.
    void runGroupedGemmAndExit()
    {
        uint64_t uid = 0;
        std::exit(groupedGemm(true, uid) ? 0 : 1);
    }

    /**
     * Converts a profile log with hipblaslt_parse_data, the converter of
     * hipblaslt-bench --yaml, and exits with 0 when every row converts. The
     * converter exits with EXIT_FAILURE on a row it rejects.
     *
     * Args:
     *     path: The profile log.
     *
     * Returns:
     *     Nothing; it exits.
     *
     * Raises:
     *     None.
     */
    void convertProfileLogAndExit(const std::string& path)
    {
        char        executable[] = "hipblaslt-test";
        char        option[]     = "--yaml";
        std::string filename     = "\"" + path + "\"";
        char*       argv[]       = {executable, option, filename.data(), nullptr};
        int         argc         = 3;
        std::exit(hipblaslt_parse_data(argc, argv) ? 0 : 2);
    }

    // Runs `run` after reloading the tuning settings. A death-test child reruns
    // SetUp, whose GEMM loads them before the case sets its tuning variables.
    void reloadTuningAndRun(void (*run)())
    {
        hipblaslt_tuning_reset_for_test();
        run();
    }

    // The build stamp a tuning file's version line must carry, or empty.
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
     * Whether this build can look a SolutionUID up. A build without a UID map,
     * such as one with HIPBLASLT_ENABLE_LAZY_LOAD=OFF, reports UIDs it cannot
     * resolve.
     *
     * Args:
     *     uid: The SolutionUID to look up.
     *
     * Returns:
     *     Whether getAlgosFromUid finds a solution for it.
     *
     * Raises:
     *     None.
     */
    bool uidResolves(uint64_t uid)
    {
        hipblasLtHandle_t handle = nullptr;
        if(hipblasLtCreate(&handle) != HIPBLAS_STATUS_SUCCESS)
            return false;
        std::vector<hipblasLtMatmulHeuristicResult_t> found;
        const bool                                    resolves
            = hipblaslt_ext::getAlgosFromUid(handle, {uid}, found) == HIPBLAS_STATUS_SUCCESS
              && !found.empty();
        hipblasLtDestroy(handle);
        return resolves;
    }

// Stops a case whose SolutionUID does not resolve. A build that ships no UID map
// (HIPBLASLT_ENABLE_LAZY_LOAD=OFF) skips it; any other build is meant to ship
// one, so the case fails.
#ifdef HIPBLASLT_TEST_NO_UID_MAP
#define REQUIRE_UID_RESOLVES(uid) \
    if(!uidResolves(uid))         \
    GTEST_SKIP() << "this build ships no SolutionUID map"
#else
#define REQUIRE_UID_RESOLVES(uid)                                       \
    ASSERT_TRUE(uidResolves(uid))                                       \
        << "SolutionUID " << hipblaslt_client::format_solution_uid(uid) \
        << " does not resolve: this build's SolutionUID map is missing or does not list it"

    // Names the directory of the library linked by linkLibraryWithoutUidMap, so
    // the death-test child that loads it can tell it is that child.
    constexpr const char* c_noUidMapDir = "hipblaslt_no_uid_map_";

    /**
     * The TensileLite library directory named in an info-level log.
     *
     * Args:
     *     log: The text of a log written with HIPBLASLT_LOG_MASK including 8.
     *
     * Returns:
     *     The directory the library was loaded from, or an empty path when the
     *     log does not name one.
     *
     * Raises:
     *     None.
     */
    std::filesystem::path libraryDirInLog(const std::string& log)
    {
        const std::string fromEnv = "Using HIPBLASLT_TENSILE_LIBPATH=";
        const std::string fromLib = "HIPBLASLT_TENSILE_LIBPATH not set: Using ";
        auto              restOf  = [&](size_t at) {
            std::string line = log.substr(at, log.find('\n', at) - at);
            if(!line.empty() && line.back() == '\r')
                line.pop_back();
            return line;
        };
        if(auto at = log.find(fromEnv); at != std::string::npos)
            return restOf(at + fromEnv.size());
        if(auto at = log.find(fromLib); at != std::string::npos)
        {
            std::istringstream in(restOf(at + fromLib.size()));
            std::string        dir;
            in >> std::quoted(dir);
            return dir;
        }
        return {};
    }

    /**
     * Fill `to` with links to every entry of `from` except the SolutionUID map,
     * so a library loaded from `to` has every kernel and no map. A file is hard
     * linked, which needs no privilege on Windows, or else symbolically linked.
     *
     * Args:
     *     from: The library directory.
     *     to: The directory to create; an existing one is replaced.
     *
     * Returns:
     *     An empty string, or what failed.
     *
     * Raises:
     *     None.
     */
    std::string linkLibraryWithoutUidMap(const std::filesystem::path& from,
                                         const std::filesystem::path& to)
    {
        namespace fs = std::filesystem;
        std::error_code error;
        fs::remove_all(to, error);
        if(!fs::create_directories(to, error))
            return "cannot create " + to.string() + ": " + error.message();
        for(const auto& entry : fs::directory_iterator(from, error))
        {
            const fs::path name = entry.path().filename();
            if(name.string().find("_UidMapping") != std::string::npos)
                continue;
            const fs::path  target = fs::absolute(entry.path());
            std::error_code linkError;
            if(entry.is_directory())
                fs::create_directory_symlink(target, to / name, linkError);
            else
            {
                fs::create_hard_link(target, to / name, linkError);
                if(linkError)
                {
                    linkError.clear();
                    fs::create_symlink(target, to / name, linkError);
                }
            }
            if(linkError)
                return "cannot link " + target.string() + ": " + linkError.message();
        }
        if(error)
            return "cannot list " + from.string() + ": " + error.message();
        return {};
    }
#endif

    /**
     * A one-row tuning file for the GEMM the cases run, stamped for this build
     * and removed when it goes out of scope.
     */
    struct TuningFile
    {
        std::string path = ::testing::TempDir() + "hipblaslt_uid_log_"
                           + std::to_string(hipblaslt_clients::processId()) + ".tuning";

        /**
         * Write the row.
         *
         * Args:
         *     index: The solution_index cell.
         *     kernelName: The kernel_name cell.
         *     uid: The SolutionUID for the solution_uid cell.
         *
         * Returns:
         *     Whether the file was written.
         *
         * Raises:
         *     None.
         */
        bool write(int index, const std::string& kernelName, uint64_t uid) const
        {
            std::ofstream file(path, std::ios::trunc);
            file << "Git Version: " << buildStamp() << "\n"
                 << "transA,transB,batch_count,m,n,k,a_type,b_type,c_type,compute_type,"
                    "solution_index,kernel_name,solution_uid\n"
                 << "N,N,1,256,256,256,f16_r,f16_r,f16_r,f32_r," << index << "," << kernelName
                 << "," << hipblaslt_client::format_solution_uid(uid) << "\n";
            return file.good();
        }

        ~TuningFile()
        {
            std::remove(path.c_str());
        }
    };

    // The cases match the exact UID of the solution that runs, which the parent
    // finds from the same heuristic, so a log naming another solution fails.
    class SolutionUidLibraryLog_pre_checkin : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            int devices = 0;
            if(hipGetDeviceCount(&devices) != hipSuccess || devices == 0)
                GTEST_SKIP() << "no GPU";
            ASSERT_TRUE(gemmSolutionUid(false, m_uid, StoredUid::Kept, &m_index))
                << "the heuristic found no solution";
            if(m_uid == 0)
                GTEST_SKIP() << "the heuristic's solution has no SolutionUID, such as a JIT kernel";
            // The logger reads its environment once per process, so each case runs
            // in a newly started copy of this binary and matches the copy's stderr.
            GTEST_FLAG_SET(death_test_style, "threadsafe");
        }

        ScopedEnv m_level{"HIPBLASLT_LOG_LEVEL", nullptr};
        ScopedEnv m_file{"HIPBLASLT_LOG_FILE", nullptr};
        ScopedEnv m_tuningMode{"HIPBLASLT_TUNING_MODE", nullptr};
        ScopedEnv m_tuningCache{"HIPBLASLT_TUNING_CACHE_PATH", nullptr};
        ScopedEnv m_override{"HIPBLASLT_TUNING_OVERRIDE_FILE", nullptr};
        uint64_t  m_uid   = 0;
        int       m_index = -1;
    };

    TEST_F(SolutionUidLibraryLog_pre_checkin, BenchLineSelectsTheSolutionByUid)
    {
        REQUIRE_UID_RESOLVES(m_uid);
        ScopedEnv mask("HIPBLASLT_LOG_MASK", "32");
        EXPECT_EXIT(runGemmAndExit(),
                    ::testing::ExitedWithCode(0),
                    "--algo_method uid --solution_uid "
                        + hipblaslt_client::format_solution_uid(m_uid) + " ");
    }

    // The log reads the UID the algo stores. With none stored it looks the UID up.
    TEST_F(SolutionUidLibraryLog_pre_checkin, BenchLineLooksUpTheUidOfAnAlgoThatStoresNone)
    {
        REQUIRE_UID_RESOLVES(m_uid);
        ScopedEnv mask("HIPBLASLT_LOG_MASK", "32");
        EXPECT_EXIT(runGemmAndExit(StoredUid::Dropped),
                    ::testing::ExitedWithCode(0),
                    "--algo_method uid --solution_uid "
                        + hipblaslt_client::format_solution_uid(m_uid) + " ");
    }

    // A stored UID that names another solution than the index that runs is not
    // logged, so the command names the index. A log that looked the UID up instead
    // of reading the stored one would select by the running solution's UID.
    TEST_F(SolutionUidLibraryLog_pre_checkin, BenchLineNamesTheIndexWhenTheStoredUidIsAnother)
    {
        uint64_t uid   = 0;
        int      index = -1;
        if(!gemmSolutionUid(false, uid, StoredUid::Foreign, &index))
            GTEST_SKIP() << "the heuristic has no second solution with another SolutionUID";
        ScopedEnv mask("HIPBLASLT_LOG_MASK", "32");
        EXPECT_EXIT(runGemmAndExit(StoredUid::Foreign),
                    ::testing::ExitedWithCode(0),
                    "--algo_method index --solution_index " + std::to_string(index) + " ");
    }

    // The expected lines are literal text: GoogleTest's Windows regex engine
    // rejects bracket expressions.
    TEST_F(SolutionUidLibraryLog_pre_checkin, ProfileLineHasTheSolutionUid)
    {
        REQUIRE_UID_RESOLVES(m_uid);
        ScopedEnv mask("HIPBLASLT_LOG_MASK", "64");
        EXPECT_EXIT(runGemmAndExit(),
                    ::testing::ExitedWithCode(0),
                    "solution_index: " + std::to_string(m_index)
                        + ", solution_uid: " + hipblaslt_client::format_solution_uid(m_uid) + ",");
    }

    // A profile line that names the index has no solution_uid, since
    // hipblaslt-bench --yaml rejects the 0u0 of a solution without one.
    TEST_F(SolutionUidLibraryLog_pre_checkin, ProfileLineThatNamesTheIndexHasNoSolutionUid)
    {
        uint64_t uid   = 0;
        int      index = -1;
        if(!gemmSolutionUid(false, uid, StoredUid::Foreign, &index))
            GTEST_SKIP() << "the heuristic has no second solution with another SolutionUID";
        ScopedEnv mask("HIPBLASLT_LOG_MASK", "64");
        EXPECT_EXIT(runGemmAndExit(StoredUid::Foreign),
                    ::testing::ExitedWithCode(0),
                    "algo_method: 2, solution_index: " + std::to_string(index)
                        + ", activation_type: ");
    }

    TEST_F(SolutionUidLibraryLog_pre_checkin, ExtendedProfileLineHasTheSolutionUid)
    {
        uint64_t uid   = 0;
        int      index = -1;
        ASSERT_TRUE(cApiGemmSolutionUid(false, uid, &index)) << "the heuristic found no solution";
        if(uid == 0)
            GTEST_SKIP() << "the C API heuristic's solution has no SolutionUID";
        REQUIRE_UID_RESOLVES(uid);
        ScopedEnv mask("HIPBLASLT_LOG_MASK", "128");
        EXPECT_EXIT(runCApiGemmAndExit(),
                    ::testing::ExitedWithCode(0),
                    "algo_method: 3, solution_index: " + std::to_string(index) + ", solution_uid: "
                        + hipblaslt_client::format_solution_uid(uid) + ", solution_Name: ");
    }

    // hipblaslt-bench --yaml rejects a solution_uid without algo_method 3, so the
    // extended profile line of a single GEMM must convert as it is written. The
    // grouped line names the method too; its per-problem sizes are written as
    // one unquoted string that is not YAML, so it does not convert.
    TEST_F(SolutionUidLibraryLog_pre_checkin, ExtendedProfileLinesReplayThroughTheYamlConverter)
    {
        uint64_t singleUid = 0, groupedUid = 0;
        ASSERT_TRUE(cApiGemmSolutionUid(false, singleUid)) << "the heuristic found no solution";
        if(singleUid == 0)
            GTEST_SKIP() << "the C API heuristic's solution has no SolutionUID";
        REQUIRE_UID_RESOLVES(singleUid);
        if(!groupedGemm(false, groupedUid))
            GTEST_SKIP() << "the library has no grouped solution for this problem";

        // A death-test child reruns the case in a process of its own, so it
        // takes the parent's file names from the environment.
        constexpr const char* c_prefixVariable = "HIPBLASLT_TEST_EXTENDED_PROFILE_PREFIX";
        const char*           inherited        = std::getenv(c_prefixVariable);
        const std::string     prefix           = inherited ? inherited
                                                           : ::testing::TempDir() + "hipblaslt_uid_extended_"
                                                   + std::to_string(hipblaslt_clients::processId());
        ScopedEnv             keepPrefix(c_prefixVariable, prefix.c_str());
        const struct
        {
            const char* name;
            void (*run)();
            uint64_t uid;
            bool     converts;
        } cases[] = {{"single", runCApiGemmAndExit, singleUid, true},
                     {"grouped", runGroupedGemmAndExit, groupedUid, false}};
        for(const auto& gemm : cases)
        {
            SCOPED_TRACE(gemm.name);
            const std::string path = prefix + "_" + gemm.name + ".yaml";
            {
                ScopedEnv mask("HIPBLASLT_LOG_MASK", "128");
                ScopedEnv file("HIPBLASLT_LOG_FILE", path.c_str());
                EXPECT_EXIT(gemm.run(), ::testing::ExitedWithCode(0), "");
            }
            std::ifstream     in(path);
            const std::string log((std::istreambuf_iterator<char>(in)),
                                  std::istreambuf_iterator<char>());
            in.close();
            if(gemm.uid != 0 && uidResolves(gemm.uid))
            {
                EXPECT_NE(log.find("algo_method: 3, solution_index: "), std::string::npos) << log;
                EXPECT_NE(
                    log.find(", solution_uid: " + hipblaslt_client::format_solution_uid(gemm.uid)
                             + ", solution_Name: "),
                    std::string::npos)
                    << log;
            }
            EXPECT_NE(log.find("solution_Name: "), std::string::npos) << log;
            if(gemm.converts)
                EXPECT_EXIT(convertProfileLogAndExit(path), ::testing::ExitedWithCode(0), "")
                    << log;
            std::remove(path.c_str());
        }
    }

    // With no algo, a cache-mode entry can launch another solution than the one
    // default selection picked. The line names the launched solution's UID, not
    // the UID the picked algo stores.
    TEST_F(SolutionUidLibraryLog_pre_checkin, ExtendedProfileLineNamesTheCachedSolutionThatLaunched)
    {
        std::vector<CApiSolution> solutions;
        ASSERT_TRUE(cApiGemm(false, solutions, 8)) << "the heuristic found no solution";
        const CApiSolution* cached = nullptr;
        for(size_t i = 1; i < solutions.size() && !cached; i++)
            if(solutions[i].uid != 0 && solutions[i].uid != solutions[0].uid
               && solutions[i].index != solutions[0].index && !solutions[i].kernelName.empty())
                cached = &solutions[i];
        if(solutions[0].uid == 0 || !cached)
            GTEST_SKIP() << "the heuristic has no two solutions with distinct SolutionUIDs";
        REQUIRE_UID_RESOLVES(cached->uid);

        const TuningFile tuning;
        ASSERT_TRUE(tuning.write(cached->index, cached->kernelName, cached->uid))
            << "could not write " << tuning.path;

        ScopedEnv mode("HIPBLASLT_TUNING_MODE", "cache");
        ScopedEnv cache("HIPBLASLT_TUNING_CACHE_PATH", tuning.path.c_str());
        ScopedEnv mask("HIPBLASLT_LOG_MASK", "128");
        EXPECT_EXIT(reloadTuningAndRun(runCApiGemmWithoutAlgoAndExit),
                    ::testing::ExitedWithCode(0),
                    "algo_method: 3, solution_index: " + std::to_string(cached->index)
                        + ", solution_uid: " + hipblaslt_client::format_solution_uid(cached->uid)
                        + ", solution_Name: ");
    }

    // A row whose UID and index both miss is reported once, with both reasons.
    TEST_F(SolutionUidLibraryLog_pre_checkin, EntryWhoseUidAndIndexBothMissIsReportedOnce)
    {
        std::vector<CApiSolution> solutions;
        ASSERT_TRUE(cApiGemm(false, solutions)) << "the heuristic found no solution";
        if(solutions[0].kernelName.empty())
            GTEST_SKIP() << "the heuristic's solution has no kernel name";
        REQUIRE_UID_RESOLVES(m_uid);

        constexpr int      c_missingIndex = 0x7fffffff;
        constexpr uint64_t c_missingUid   = UINT64_MAX;
        const TuningFile   tuning;
        ASSERT_TRUE(tuning.write(c_missingIndex, solutions[0].kernelName, c_missingUid))
            << "could not write " << tuning.path;

        ScopedEnv overrideFile("HIPBLASLT_TUNING_OVERRIDE_FILE", tuning.path.c_str());
        ScopedEnv mask("HIPBLASLT_LOG_MASK", "8");
        EXPECT_EXIT(reloadTuningAndRun(runCApiGemmAndExit),
                    ::testing::ExitedWithCode(0),
                    "Ignoring tuning file entry: index " + std::to_string(c_missingIndex)
                        + " is not in this library; its SolutionUID "
                        + hipblaslt_client::format_solution_uid(c_missingUid)
                        + " is not in this library");
    }

    // Without a UID map, replay does not look a row's UID up, which would log the
    // missing map for every row on every query, and a row whose index misses says
    // that no map is loaded. A build that ships a map replays against a copy of
    // its library without the map, linked into a temporary directory.
    TEST_F(SolutionUidLibraryLog_pre_checkin, EntryUidIsNotLookedUpWithoutAUidMap)
    {
        std::vector<CApiSolution> solutions;
        ASSERT_TRUE(cApiGemm(false, solutions)) << "the heuristic found no solution";
        if(solutions[0].kernelName.empty())
            GTEST_SKIP() << "the heuristic's solution has no kernel name";

        constexpr int    c_missingIndex = 0x7fffffff;
        const TuningFile tuning;
        ASSERT_TRUE(tuning.write(c_missingIndex, solutions[0].kernelName, m_uid))
            << "could not write " << tuning.path;
        const std::string logPath = tuning.path + ".log";

        std::string noMapDir;
#ifndef HIPBLASLT_TEST_NO_UID_MAP
        // The replay child reruns this case with HIPBLASLT_TENSILE_LIBPATH set to
        // the linked directory, which the parent made and removes. It reaches the
        // first death test too, without running it, so that its replay is the
        // second, as in the parent.
        const char* libPath = std::getenv("HIPBLASLT_TENSILE_LIBPATH");
        {
            ScopedEnv mask("HIPBLASLT_LOG_MASK", "8");
            ScopedEnv file("HIPBLASLT_LOG_FILE", logPath.c_str());
            EXPECT_EXIT(runCApiGemmAndExit(), ::testing::ExitedWithCode(0), "");
        }
        if(libPath && std::strstr(libPath, c_noUidMapDir))
            noMapDir = libPath;
        else
        {
            std::ifstream     in(logPath);
            const std::string log((std::istreambuf_iterator<char>(in)),
                                  std::istreambuf_iterator<char>());
            in.close();
            std::remove(logPath.c_str());
            const std::filesystem::path libraryDir = libraryDirInLog(log);
            ASSERT_FALSE(libraryDir.empty()) << "the log names no library directory:\n" << log;

            noMapDir = ::testing::TempDir() + c_noUidMapDir
                       + std::to_string(hipblaslt_clients::processId());
            const std::string linkError = linkLibraryWithoutUidMap(libraryDir, noMapDir);
            ASSERT_TRUE(linkError.empty()) << linkError;
        }
#endif

        {
            std::optional<ScopedEnv> libraryPath;
            if(!noMapDir.empty())
                libraryPath.emplace("HIPBLASLT_TENSILE_LIBPATH", noMapDir.c_str());
            ScopedEnv overrideFile("HIPBLASLT_TUNING_OVERRIDE_FILE", tuning.path.c_str());
            ScopedEnv mask("HIPBLASLT_LOG_MASK", "9");
            ScopedEnv file("HIPBLASLT_LOG_FILE", logPath.c_str());
            EXPECT_EXIT(reloadTuningAndRun(runCApiGemmAndExit), ::testing::ExitedWithCode(0), "");
        }
        if(!noMapDir.empty())
        {
            std::error_code error;
            std::filesystem::remove_all(noMapDir, error);
        }

        std::ifstream     in(logPath);
        const std::string log((std::istreambuf_iterator<char>(in)),
                              std::istreambuf_iterator<char>());
        in.close();
        std::remove(logPath.c_str());
        EXPECT_NE(log.find("Ignoring tuning file entry: index " + std::to_string(c_missingIndex)
                           + " is not in this library; no SolutionUID map is loaded, so its "
                             "SolutionUID "
                           + hipblaslt_client::format_solution_uid(m_uid) + " was not looked up"),
                  std::string::npos)
            << log;
        EXPECT_EQ(log.find("no SolutionUID map loaded from"), std::string::npos) << log;
    }
} // namespace
