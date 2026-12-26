/*******************************************************************************
 *
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 *******************************************************************************/

// Regression test for the multi-stream Stream-K deadlock (ROCM-29670).
//
// Stream-K's remainder path synchronises workgroups through a flag region. That
// region used to be shared by every stream on a handle, so two Stream-K kernels
// running concurrently could clear a flag the other was still spinning on and
// the waiting workgroup would spin forever. Each stream now gets its own block
// of handle->StreamKFlags.
//
// The test fans the same GEMM out over many streams and joins them back, which
// raises the concurrency enough to hit the hazard: against a library without
// the fix, gfx950 stops draining on the first iteration.
//
// Progress is polled with hipStreamQuery against a stall budget rather than a
// blocking wait, so a deadlock fails the case with a message instead of hanging
// the job. The budget is re-armed every iteration and only starts once the
// iteration is fully enqueued, so it measures the queue failing to drain, not a
// slow device or slow host-side work such as a first code object load. Once it
// does expire the process exits without unwinding, because the queue is wedged
// and hipFree and hipStreamDestroy would block too.
//
// The case skips unless the library's own launch summary shows the GEMM taking
// the flag-synchronised remainder path, since a pass would be meaningless
// otherwise.

#include "client_process.hpp"
#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>

#include "streamk_test_util.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

// Re-reads TENSILE_DB inside libhipblaslt.so; see streamk5_test.cpp.
extern "C" void hipblaslt_debug_reload();

namespace
{
    using namespace streamk_test;

    // Shape the customer workload deadlocked on.
    constexpr int64_t kM = 1024;
    constexpr int64_t kN = 7168;
    constexpr int64_t kK = 4096;

    // The hazard needs a grid that does not divide the tile count. The CU
    // budget nudges the heuristic toward one for this shape, but it is only a
    // hint, so whether a device actually gets there is read back from the
    // launch. The API attribute is used because the TENSILE_PERSISTENT_*
    // variables are cached on first read.
    constexpr int32_t kSmCountTarget = 96;

    constexpr int kStreams    = 32;
    constexpr int kIterations = 500;

    // How long the queue may go without draining a single iteration, counted
    // from when that iteration is fully enqueued, before the run is called
    // deadlocked. A slow device takes many of these in a row and is never
    // killed for being slow.
    constexpr int kStallSeconds = 60;

    constexpr char kLaunchSummaryBit[]    = "0x200000";
    constexpr char kLaunchSummaryMarker[] = "TensileLite::StreamK LAUNCH SUMMARY";

    // Turns on the Stream-K launch summary and captures std::cerr for its
    // lifetime, restoring both on the way out.
    class LaunchSummaryCapture
    {
    public:
        LaunchSummaryCapture()
            : m_hadPrior(std::getenv("TENSILE_DB") != nullptr)
            , m_prior(m_hadPrior ? std::getenv("TENSILE_DB") : "")
            , m_savedCerr(std::cerr.rdbuf(m_captured.rdbuf()))
        {
            hipblaslt_clients::setEnv("TENSILE_DB", kLaunchSummaryBit, 1);
            hipblaslt_debug_reload();
        }

        ~LaunchSummaryCapture()
        {
            if(m_hadPrior)
                hipblaslt_clients::setEnv("TENSILE_DB", m_prior.c_str(), 1);
            else
                hipblaslt_clients::unsetEnv("TENSILE_DB");
            hipblaslt_debug_reload();
            std::cerr.rdbuf(m_savedCerr);
        }

        LaunchSummaryCapture(const LaunchSummaryCapture&)            = delete;
        LaunchSummaryCapture& operator=(const LaunchSummaryCapture&) = delete;

        // The first summary printed so far, or empty if there is none.
        std::string summary() const
        {
            const std::string out = m_captured.str();
            const auto        at  = out.find(kLaunchSummaryMarker);
            return at == std::string::npos ? std::string() : out.substr(at);
        }

    private:
        bool               m_hadPrior;
        std::string        m_prior;
        std::ostringstream m_captured;
        std::streambuf*    m_savedCerr;
    };

    // Value of a "key = value" line in a launch summary, or empty.
    std::string summaryField(const std::string& summary, const std::string& key)
    {
        std::istringstream in(summary);
        for(std::string line; std::getline(in, line);)
        {
            const auto eq = line.find(" = ");
            if(eq == std::string::npos)
                continue;
            const auto first = line.find_first_not_of(' ');
            const auto last  = line.find_last_not_of(' ', eq);
            if(first <= last && line.compare(first, last - first + 1, key) == 0)
                return line.substr(eq + 3);
        }
        return {};
    }

    TEST(StreamKMultiStream, ConcurrentStreamsDoNotDeadlock)
    {
        if(!gpuAvailable())
            GTEST_SKIP() << "No GPU available";

        Resources r;
        createProblem(r, kM, kN, kK);
        if(::testing::Test::IsSkipped() || ::testing::Test::HasFatalFailure())
            return;
        ASSERT_EQ(hipblasLtMatmulDescSetAttribute(r.desc,
                                                  HIPBLASLT_MATMUL_DESC_SM_COUNT_TARGET,
                                                  &kSmCountTarget,
                                                  sizeof(kSmCountTarget)),
                  HIPBLAS_STATUS_SUCCESS);

        hipblasLtMatmulHeuristicResult_t heuristic{};
        int                              returned = 0;
        ASSERT_EQ(hipblasLtMatmulAlgoGetHeuristic(r.handle,
                                                  r.desc,
                                                  r.layA,
                                                  r.layB,
                                                  r.layD,
                                                  r.layD,
                                                  r.pref,
                                                  1,
                                                  &heuristic,
                                                  &returned),
                  HIPBLAS_STATUS_SUCCESS);
        if(returned == 0)
            GTEST_SKIP() << "No solution for " << kM << "x" << kN << "x" << kK << " on this device";

        // A and B are read-only, so every stream can share them. Only D and
        // the workspace have to be private, and the workspace is sized from
        // what the chosen solution actually asks for rather than the budget,
        // which keeps 32 streams inside a gigabyte.
        const size_t bytesA  = static_cast<size_t>(kM * kK) * sizeof(uint16_t);
        const size_t bytesB  = static_cast<size_t>(kK * kN) * sizeof(uint16_t);
        const size_t bytesD  = static_cast<size_t>(kM * kN) * sizeof(uint16_t);
        const size_t bytesWs = heuristic.workspaceSize;

        if(hipMalloc(&r.dA, bytesA) != hipSuccess || hipMalloc(&r.dB, bytesB) != hipSuccess)
            GTEST_SKIP() << "Insufficient device memory for the shared operands";
        static_cast<void>(hipMemset(r.dA, 0, bytesA));
        static_cast<void>(hipMemset(r.dB, 0, bytesB));

        for(int i = 0; i < kStreams; ++i)
        {
            void* d  = nullptr;
            void* ws = nullptr;
            if(hipMalloc(&d, bytesD) != hipSuccess
               || (bytesWs > 0 && hipMalloc(&ws, bytesWs) != hipSuccess))
            {
                static_cast<void>(hipFree(d));
                static_cast<void>(hipFree(ws));
                GTEST_SKIP() << "Insufficient device memory for " << kStreams << " streams";
            }
            r.dD.push_back(d);
            r.dWs.push_back(ws);

            hipStream_t s = nullptr;
            if(hipStreamCreate(&s) != hipSuccess)
                GTEST_SKIP() << "Could not create " << kStreams << " streams";
            r.streams.push_back(s);
        }

        const float alpha = 1.0f, beta = 0.0f;

        // One GEMM on its own first, to read what the library actually
        // launches. Alone on one stream the hazard cannot occur, so it is
        // waited on without a budget; it is also the first launch of this
        // solution, whose code object load can take minutes on some platforms.
        std::string summary;
        {
            LaunchSummaryCapture capture;
            ASSERT_EQ(hipblasLtMatmul(r.handle,
                                      r.desc,
                                      &alpha,
                                      r.dA,
                                      r.layA,
                                      r.dB,
                                      r.layB,
                                      &beta,
                                      r.dD[0],
                                      r.layD,
                                      r.dD[0],
                                      r.layD,
                                      &heuristic.algo,
                                      r.dWs[0],
                                      bytesWs,
                                      r.streams[0]),
                      HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipStreamSynchronize(r.streams[0]), hipSuccess);
            summary = capture.summary();
        }
        if(summary.empty())
            GTEST_SKIP()
                << "The chosen solution is not Stream-K, so the remainder path is not reached";

        // The flags are only read by a static Stream-K launch with tree
        // reduction whose grid does not divide the tile count, which is what
        // leaves partial tiles to fix up. SM_COUNT_TARGET is only a hint, so
        // the heuristic is free to pick a grid that divides evenly.
        const bool streamK = summary.find("TileProcessingStrategy=StreamK") != std::string::npos;
        const bool staticGrid
            = summary.find("EffectiveWorkAssignment=StaticGrid") != std::string::npos;
        const std::string reduction = summaryField(summary, "reduction");
        const std::string dpOnly    = summaryField(summary, "dpOnly");
        const std::string gridText  = summaryField(summary, "final");
        const std::string tilesText = summaryField(summary, "tiles");
        const size_t      grid      = std::strtoull(gridText.c_str(), nullptr, 10);
        const size_t      tiles     = std::strtoull(tilesText.c_str(), nullptr, 10);
        if(!streamK || !staticGrid || reduction != "tree" || dpOnly != "no" || grid == 0
           || tiles % grid == 0)
            GTEST_SKIP() << "The Stream-K launch does not reach the remainder path (Stream-K: "
                         << (streamK ? "yes" : "no")
                         << ", static grid: " << (staticGrid ? "yes" : "no")
                         << ", reduction: " << reduction << ", dpOnly: " << dpOnly
                         << ", grid: " << gridText << ", tiles: " << tilesText
                         << "). Setting TENSILE_PERSISTENT_FIXED_GRID before the process "
                            "starts, to a grid that does not divide the tile count, forces it.";

        hipStream_t main = nullptr;
        ASSERT_EQ(hipStreamCreate(&main), hipSuccess);
        r.streams.push_back(main);

        for(int iter = 0; iter < kIterations; ++iter)
        {
            // Fan out from one stream and join back, so the side streams run
            // their Stream-K kernels against each other rather than in turn.
            hipEvent_t fork = nullptr;
            ASSERT_EQ(hipEventCreateWithFlags(&fork, hipEventDisableTiming), hipSuccess);
            ASSERT_EQ(hipEventRecord(fork, main), hipSuccess);

            std::vector<hipEvent_t> joins;
            joins.reserve(kStreams);
            for(int i = 0; i < kStreams; ++i)
            {
                ASSERT_EQ(hipStreamWaitEvent(r.streams[i], fork, 0), hipSuccess);
                ASSERT_EQ(hipblasLtMatmul(r.handle,
                                          r.desc,
                                          &alpha,
                                          r.dA,
                                          r.layA,
                                          r.dB,
                                          r.layB,
                                          &beta,
                                          r.dD[i],
                                          r.layD,
                                          r.dD[i],
                                          r.layD,
                                          &heuristic.algo,
                                          r.dWs[i],
                                          bytesWs,
                                          r.streams[i]),
                          HIPBLAS_STATUS_SUCCESS);

                hipEvent_t join = nullptr;
                ASSERT_EQ(hipEventCreateWithFlags(&join, hipEventDisableTiming), hipSuccess);
                ASSERT_EQ(hipEventRecord(join, r.streams[i]), hipSuccess);
                joins.push_back(join);
            }
            for(auto e : joins)
                ASSERT_EQ(hipStreamWaitEvent(main, e, 0), hipSuccess);

            const auto stallAt
                = std::chrono::steady_clock::now() + std::chrono::seconds(kStallSeconds);

            while(hipStreamQuery(main) == hipErrorNotReady)
            {
                if(std::chrono::steady_clock::now() > stallAt)
                {
                    std::fprintf(stderr,
                                 "\n[  FAILED  ] StreamKMultiStream.ConcurrentStreamsDoNotDeadlock\n"
                                 "  Iteration %d of %d has not drained in %d s across %d streams.\n"
                                 "  The Stream-K flag region may be shared across streams;\n"
                                 "  see ROCM-29670. Exiting without cleanup because the queue\n"
                                 "  is wedged and hipFree would block as well.\n\n",
                                 iter,
                                 kIterations,
                                 kStallSeconds,
                                 kStreams);
                    std::fflush(stderr);
                    ADD_FAILURE() << kStreams << " concurrent streams stopped draining at iteration "
                                  << iter;
                    std::_Exit(1);
                }
            }

            static_cast<void>(hipEventDestroy(fork));
            for(auto e : joins)
                static_cast<void>(hipEventDestroy(e));
        }

        EXPECT_EQ(hipStreamSynchronize(main), hipSuccess);
        EXPECT_EQ(hipGetLastError(), hipSuccess);
    }

    // A handle owns a fixed number of Stream-K flag blocks, one per distinct
    // stream, claimed on that stream's first matmul whose kernel reads the
    // flags and held until the handle is destroyed. Past that such a matmul
    // is refused with an error.
    //
    // Refusing is the deliberate choice: handing back an already-claimed block
    // would put two streams back on shared flags, which is the deadlock this
    // separation exists to prevent, and the caller would be told everything
    // succeeded while a workgroup spins forever. This test pins that contract
    // down so it cannot quietly regress to sharing.
    //
    // Raising c_syncSkStreamSlots is a fine thing to do; it just has to be
    // matched here.
    constexpr int kStreamCapacity = 64;

    // Streams past the capacity, for the tests that step beyond it.
    constexpr int kExtraStreams = 6;

    // Fixed so that the operands of every stream fit comfortably; only the
    // claims in front of the launches are measured.
    constexpr int64_t kCapacitySize = 1024;

    // Allocates A, B, one workspace of `bytesWs`, and `streams` D buffers and
    // streams. Skips on failure, so callers check IsSkipped().
    void allocateStreams(Resources& r, int streams, size_t bytesWs)
    {
        const size_t bytes = static_cast<size_t>(kCapacitySize * kCapacitySize) * sizeof(uint16_t);
        void*        ws    = nullptr;
        if(hipMalloc(&r.dA, bytes) != hipSuccess || hipMalloc(&r.dB, bytes) != hipSuccess
           || (bytesWs > 0 && hipMalloc(&ws, bytesWs) != hipSuccess))
            GTEST_SKIP() << "Insufficient device memory";
        r.dWs.push_back(ws);
        static_cast<void>(hipMemset(r.dA, 0, bytes));
        static_cast<void>(hipMemset(r.dB, 0, bytes));

        // One D per stream so concurrent launches are not racing each other's
        // output.
        for(int i = 0; i < streams; ++i)
        {
            void* d = nullptr;
            if(hipMalloc(&d, bytes) != hipSuccess)
                GTEST_SKIP() << "Insufficient device memory for " << streams << " outputs";
            r.dD.push_back(d);

            hipStream_t s = nullptr;
            if(hipStreamCreate(&s) != hipSuccess)
                GTEST_SKIP() << "Could not create " << streams << " streams";
            r.streams.push_back(s);
        }
    }

    // Waits for the launch: the streams share one workspace, and the claim is
    // host-side bookkeeping that overlapping launches would not exercise more.
    hipblasStatus_t matmulOnStream(Resources&                              r,
                                   const hipblasLtMatmulHeuristicResult_t& heuristic,
                                   int                                     i)
    {
        const float           alpha  = 1.0f, beta = 0.0f;
        const hipblasStatus_t status = hipblasLtMatmul(r.handle,
                                                       r.desc,
                                                       &alpha,
                                                       r.dA,
                                                       r.layA,
                                                       r.dB,
                                                       r.layB,
                                                       &beta,
                                                       r.dD[i],
                                                       r.layD,
                                                       r.dD[i],
                                                       r.layD,
                                                       &heuristic.algo,
                                                       r.dWs[0],
                                                       heuristic.workspaceSize,
                                                       r.streams[i]);
        EXPECT_EQ(hipStreamSynchronize(r.streams[i]), hipSuccess);
        return status;
    }

    TEST(StreamKMultiStream, StreamsBeyondCapacityAreRejected)
    {
        if(!gpuAvailable())
            GTEST_SKIP() << "No GPU available";

        Resources r;
        createProblem(r, kCapacitySize, kCapacitySize, kCapacitySize);
        if(::testing::Test::IsSkipped() || ::testing::Test::HasFatalFailure())
            return;

        // Only a kernel that reads the flags claims a block, so the test needs
        // one; the other kernel shows that streams it ran on claimed nothing.
        hipblasLtMatmulHeuristicResult_t streamK{}, plain{};
        if(!findAlgo(r, true, streamK))
            GTEST_SKIP() << "No Stream-K kernel that reads the flag blocks supports "
                         << kCapacitySize << "^3 BF16 on this device";
        const bool havePlain = findAlgo(r, false, plain);
        SCOPED_TRACE(hipblaslt_ext::getKernelNameFromAlgo(r.handle, streamK.algo));

        const int total = kExtraStreams + kStreamCapacity;
        allocateStreams(r, total, std::max(streamK.workspaceSize, plain.workspaceSize));
        if(::testing::Test::IsSkipped() || ::testing::Test::HasFatalFailure())
            return;

        // Streams [0, kExtraStreams) first run only matmuls that do not read
        // the flags, which must leave every block free for the Stream-K
        // matmuls on the kStreamCapacity streams after them.
        if(havePlain)
            for(int i = 0; i < kExtraStreams; ++i)
                EXPECT_EQ(matmulOnStream(r, plain, i), HIPBLAS_STATUS_SUCCESS)
                    << "stream " << i << ": a matmul that does not read the Stream-K flags";

        for(int i = kExtraStreams; i < total; ++i)
            EXPECT_EQ(matmulOnStream(r, streamK, i), HIPBLAS_STATUS_SUCCESS)
                << "stream " << i << " is Stream-K stream " << i - kExtraStreams + 1 << " of the "
                << kStreamCapacity << "-block capacity and should have been served";

        // Every block is taken now, so a Stream-K matmul on any further stream
        // is refused, while one that does not read the flags still runs there.
        for(int i = 0; i < kExtraStreams; ++i)
        {
            EXPECT_EQ(matmulOnStream(r, streamK, i), HIPBLAS_STATUS_INTERNAL_ERROR)
                << "stream " << i << " is past the " << kStreamCapacity
                << "-block capacity, so it must be refused rather than handed a block "
                   "another stream already owns";
            if(havePlain)
                EXPECT_EQ(matmulOnStream(r, plain, i), HIPBLAS_STATUS_SUCCESS)
                    << "stream " << i << ": a matmul that does not read the Stream-K flags "
                    << "must not depend on a free block";
        }

        // The streams that hold a block keep it.
        EXPECT_EQ(matmulOnStream(r, streamK, total - 1), HIPBLAS_STATUS_SUCCESS);

        EXPECT_EQ(hipDeviceSynchronize(), hipSuccess);
    }

    // rocm-libraries#14298: a matmul whose kernel does not read the Stream-K
    // flags claims no block, so one handle serves it on any number of streams.
    TEST(StreamKMultiStream, NonStreamKMatmulsServeStreamsBeyondCapacity)
    {
        if(!gpuAvailable())
            GTEST_SKIP() << "No GPU available";

        Resources r;
        createProblem(r, kCapacitySize, kCapacitySize, kCapacitySize);
        if(::testing::Test::IsSkipped() || ::testing::Test::HasFatalFailure())
            return;

        hipblasLtMatmulHeuristicResult_t plain{};
        if(!findAlgo(r, false, plain))
            GTEST_SKIP() << "No kernel that leaves the Stream-K flags alone supports "
                         << kCapacitySize << "^3 BF16 on this device";
        SCOPED_TRACE(hipblaslt_ext::getKernelNameFromAlgo(r.handle, plain.algo));

        const int total = kStreamCapacity + kExtraStreams;
        allocateStreams(r, total, plain.workspaceSize);
        if(::testing::Test::IsSkipped() || ::testing::Test::HasFatalFailure())
            return;

        for(int i = 0; i < total; ++i)
            EXPECT_EQ(matmulOnStream(r, plain, i), HIPBLAS_STATUS_SUCCESS)
                << "stream " << i + 1 << " of " << total
                << ": the kernel does not read the Stream-K flags, so the number of streams "
                   "the handle has served must not matter";
    }
} // namespace
