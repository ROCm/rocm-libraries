// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

// Rank-child scenarios for HIPBLASLT_EXPERIMENTAL_A2A_COMPLETION_DEFERRED, run by
// run_rank_child when A2A_DEFERRED_SCENARIO is set. GemmA2A epilogue only.

#include "a2a_bench.hpp"
#include "testing_multi_gpu.hpp"

#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

namespace hipblaslt_bench
{
    enum class DeferredScenario
    {
        None,
        Immediate,
        Interleaved,
        InterleavedReverse,
        Records,
        Skip,
        Unknown,
    };

    inline bool deferred_env_set(const char* name)
    {
        const char* value = std::getenv(name);
        return value != nullptr && *value != '\0';
    }

    inline DeferredScenario parse_deferred_scenario(const char* name)
    {
        if(name == nullptr || name[0] == '\0')
            return DeferredScenario::None;
        if(std::strcmp(name, "immediate") == 0)
            return DeferredScenario::Immediate;
        if(std::strcmp(name, "interleaved") == 0)
            return DeferredScenario::Interleaved;
        if(std::strcmp(name, "interleaved-reverse") == 0)
            return DeferredScenario::InterleavedReverse;
        if(std::strcmp(name, "records") == 0)
            return DeferredScenario::Records;
        if(std::strcmp(name, "skip") == 0)
            return DeferredScenario::Skip;
        return DeferredScenario::Unknown;
    }

    // Launches i and i + 2 share a channel and a receive slice and get opposite signs of B.
    inline bool deferred_b_flipped(int64_t launchIndex)
    {
        return (launchIndex / 2) % 2 == 1;
    }

    struct DeviceAllocation
    {
        DeviceAllocation() = default;
        ~DeviceAllocation()
        {
            static_cast<void>(hipFree(ptr));
        }
        DeviceAllocation(const DeviceAllocation&)            = delete;
        DeviceAllocation& operator=(const DeviceAllocation&) = delete;

        bool allocate(size_t bytes)
        {
            return hipMalloc(&ptr, bytes) == hipSuccess;
        }

        void* ptr = nullptr;
    };

    constexpr int64_t kSkipShard = 8;

    struct DeferredRank
    {
        const LauncherEnv&                      env;
        const Arguments&                        arg;
        RankResources&                          res;
        const hipblasLtMatmulHeuristicResult_t& heur;
        const CollectiveAgreement&              agreement;

        DeviceAllocation negB, secondD, referenceD, localD, snapshot;

        // Copies of this rank's receive slices taken right after the wait, and the peers' maps of
        // them.
        DeviceAllocation afterWait[kRecvSlices];
        void* afterWaitPtrs[kRecvSlices][HIPBLASLT_EXPERIMENTAL_DEVICE_COMM_MAX_WORLD] = {};

        ~DeferredRank()
        {
            for(uint32_t s = 0; s < kRecvSlices; ++s)
                for(void* p : afterWaitPtrs[s])
                    if(p != nullptr && p != afterWait[s].ptr)
                        static_cast<void>(hipIpcCloseMemHandle(p));
        }

        size_t bytesD() const
        {
            return size_t(arg.M[0]) * arg.N[0] * sizeof(hipblasLtBfloat16);
        }

        size_t bytesRecv() const
        {
            return size_t(arg.a2a_world) * arg.N[0] * shard_of(arg) * sizeof(hipblasLtBfloat16);
        }

        const hipblasLtExperimentalSdmaQueue_t* queuesFor(uint32_t channel) const
        {
            return channel == 1 && res.separateChannelQueues ? res.channelQueues : res.queues;
        }

        const void* bFor(bool flipped) const
        {
            return flipped ? negB.ptr : res.dB;
        }

        bool prepare()
        {
            const size_t bytesB = size_t(arg.K[0]) * arg.N[0] * sizeof(hipblasLtBfloat16);
            if(!negB.allocate(bytesB) || !secondD.allocate(bytesD())
               || !referenceD.allocate(bytesD()) || !localD.allocate(bytesD())
               || !snapshot.allocate(bytesRecv()))
            {
                hipblaslt_cerr << "error: cannot allocate the deferred scenario buffers\n";
                return false;
            }

            for(DeviceAllocation& copy : afterWait)
                if(!copy.allocate(bytesRecv()))
                {
                    hipblaslt_cerr << "error: cannot allocate the deferred scenario buffers\n";
                    return false;
                }
            for(uint32_t s = 0; s < kRecvSlices; ++s)
                if(!exchange_ipc_pointers(env, *res.rendezvous, afterWait[s].ptr, afterWaitPtrs[s]))
                    return false;

            std::vector<hipblasLtBfloat16> b(bytesB / sizeof(hipblasLtBfloat16));
            CHECK_HIP_RC(hipMemcpy(b.data(), res.dB, bytesB, hipMemcpyDeviceToHost));
            for(hipblasLtBfloat16& v : b)
                v = hipblasLtBfloat16(-float(v));
            CHECK_HIP_RC(hipMemcpy(negB.ptr, b.data(), bytesB, hipMemcpyHostToDevice));
            return true;
        }

        bool prepareLocalGemm()
        {
            CHECK_LT_RC(hipblasLtMatmulDescCreate(&res.plainMm, HIPBLAS_COMPUTE_32F, HIP_R_32F));
            const hipblasOperation_t opT = HIPBLAS_OP_T;
            CHECK_LT_RC(hipblasLtMatmulDescSetAttribute(
                res.plainMm, HIPBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
            int plainCount = 0;
            CHECK_LT_RC(hipblasLtMatmulAlgoGetHeuristic(res.handle,
                                                        res.plainMm,
                                                        res.lay[0],
                                                        res.lay[1],
                                                        res.lay[2],
                                                        res.lay[3],
                                                        res.pref,
                                                        1,
                                                        &res.plainHeur,
                                                        &plainCount));
            if(plainCount == 0)
            {
                hipblaslt_cerr << "error: no plain GEMM solution for the local work\n";
                return false;
            }
            return true;
        }

        hipblasStatus_t launch(uint32_t                                 channel,
                               uint32_t                                 slice,
                               const void*                              b,
                               void*                                    d,
                               hipblasLtExperimentalA2ACompletionMode_t mode)
        {
            const auto set
                = [&](hipblasLtExperimentalFusionAttribute_t attr, const void* value, size_t size) {
                      return hipblasLtExperimentalFusionSetAttribute(res.fused, attr, value, size);
                  };
            hipblasStatus_t status
                = set(HIPBLASLT_EXPERIMENTAL_FUSION_COMM_CHANNEL, &channel, sizeof(channel));
            if(status == HIPBLAS_STATUS_SUCCESS)
                status = set(HIPBLASLT_EXPERIMENTAL_FUSION_A2A_RECV_PTRS,
                             res.recvPtrs[slice],
                             arg.a2a_world * sizeof(res.recvPtrs[slice][0]));
            if(status == HIPBLAS_STATUS_SUCCESS)
                status = set(HIPBLASLT_EXPERIMENTAL_FUSION_A2A_SDMA_QUEUES,
                             queuesFor(channel),
                             arg.a2a_world * sizeof(res.queues[0]));
            if(status == HIPBLAS_STATUS_SUCCESS)
                status
                    = set(HIPBLASLT_EXPERIMENTAL_FUSION_A2A_COMPLETION_MODE, &mode, sizeof(mode));
            if(status != HIPBLAS_STATUS_SUCCESS)
                return status;

            const float alpha = 1.0f, beta = float(arg.beta);
            return hipblasLtMatmul(res.handle,
                                   res.mm,
                                   &alpha,
                                   res.dA,
                                   res.lay[0],
                                   b,
                                   res.lay[1],
                                   &beta,
                                   res.dC,
                                   res.lay[2],
                                   d,
                                   res.lay[3],
                                   &heur.algo,
                                   res.workspace,
                                   kWorkspaceSize,
                                   res.stream);
        }

        hipblasStatus_t localGemm(const void* b)
        {
            const float alpha = 1.0f, beta = 0.0f;
            return hipblasLtMatmul(res.handle,
                                   res.plainMm,
                                   &alpha,
                                   res.dA,
                                   res.lay[0],
                                   b,
                                   res.lay[1],
                                   &beta,
                                   localD.ptr,
                                   res.lay[2],
                                   localD.ptr,
                                   res.lay[3],
                                   &res.plainHeur.algo,
                                   res.workspace,
                                   kWorkspaceSize,
                                   res.stream);
        }

        hipblasStatus_t setExtent(int64_t extent)
        {
            return hipblasLtExperimentalFusionSetAttribute(
                res.fused, HIPBLASLT_EXPERIMENTAL_FUSION_A2A_EXTENT, &extent, sizeof(extent));
        }

        bool copyRecv(uint32_t slice, void* dst)
        {
            return hipMemcpyAsync(
                       dst, res.dRecv[slice], bytesRecv(), hipMemcpyDeviceToDevice, res.stream)
                   == hipSuccess;
        }

        // Compares the copy taken right after the wait with the gold, as check_recv does the
        // receive slice.
        bool checkAfterWait(uint32_t                        slice,
                            int64_t                         launchIndex,
                            const void*                     dSource,
                            std::vector<hipblasLtBfloat16>& gold,
                            std::vector<hipblasLtBfloat16>& landed)
        {
            const bool same = check_recv(
                env, arg, res, launchIndex, gold, landed, dSource, afterWaitPtrs[slice]);
            if(!same)
                hipblaslt_cerr
                    << "error: rank " << env.rank << ": launch " << launchIndex
                    << ": the receive slice copied after the wait differs from the gold\n";
            return same;
        }

        hipblasStatus_t wait(uint32_t channel)
        {
            return hipblasLtExperimentalDeviceCommWait(res.handle, channel, 0, res.stream);
        }

        bool expect(const char* what, hipblasStatus_t got, hipblasStatus_t wanted)
        {
            if(got == wanted)
                return true;
            hipblaslt_cerr << "error: rank " << env.rank << ": " << what << " -> " << int(got)
                           << ", expected " << int(wanted) << "\n";
            return false;
        }

        bool agreeOk(bool ok)
        {
            return agreement.agree(ok, std::logical_and<>{});
        }

        bool launchedOnEveryRank(bool ok)
        {
            if(agreeOk(ok))
                return true;
            hipblaslt_cerr << "error: rank " << env.rank << ": a launch failed on some rank\n";
            return false;
        }

        bool sync()
        {
            return hipStreamSynchronize(res.stream) == hipSuccess;
        }

        bool flagsAllZero()
        {
            size_t bytes = 0;
            CHECK_LT_RC(hipblasLtExperimentalDeviceCommFlagBytes(kCommChannels, &bytes));
            std::vector<unsigned char> flags(bytes);
            CHECK_HIP_RC(hipMemcpy(flags.data(), res.dFlags, bytes, hipMemcpyDeviceToHost));
            size_t nonzero = 0;
            for(unsigned char byte : flags)
                nonzero += byte != 0;
            if(nonzero != 0)
                hipblaslt_cerr << "error: rank " << env.rank << ": " << nonzero
                               << " flag region bytes are nonzero after the last wait\n";
            return nonzero == 0;
        }

        bool sameBytes(const void* x, const void* y, size_t bytes)
        {
            std::vector<unsigned char> hx(bytes), hy(bytes);
            CHECK_HIP_RC(hipMemcpy(hx.data(), x, bytes, hipMemcpyDeviceToHost));
            CHECK_HIP_RC(hipMemcpy(hy.data(), y, bytes, hipMemcpyDeviceToHost));
            return std::memcmp(hx.data(), hy.data(), bytes) == 0;
        }

        // What this rank sent to `peer` in `slice`.
        bool readSent(uint32_t slice, uint32_t peer, std::vector<hipblasLtBfloat16>& out)
        {
            const size_t block = size_t(arg.N[0]) * shard_of(arg);
            out.resize(block);
            CHECK_HIP_RC(hipMemcpy(out.data(),
                                   static_cast<const hipblasLtBfloat16*>(res.recvPtrs[slice][peer])
                                       + size_t(env.rank) * block,
                                   block * sizeof(hipblasLtBfloat16),
                                   hipMemcpyDeviceToHost));
            return true;
        }

        // D and what this rank sent in `slice` equal those of the IN_KERNEL_FULL launch that
        // wrote referenceD and `referenceSlice`.
        bool matchesReference(uint32_t slice, uint32_t referenceSlice)
        {
            bool                           same = sameBytes(res.dD, referenceD.ptr, bytesD());
            std::vector<hipblasLtBfloat16> mine, reference;
            for(uint32_t p = 0; p < arg.a2a_world; ++p)
            {
                if(!readSent(slice, p, mine) || !readSent(referenceSlice, p, reference))
                    return false;
                same = same
                       && std::memcmp(mine.data(), reference.data(), mine.size() * sizeof(mine[0]))
                              == 0;
            }
            if(!same)
                hipblaslt_cerr << "error: rank " << env.rank
                               << ": the deferred result differs from the IN_KERNEL_FULL one\n";
            return same;
        }

        // Each launch is waited at once, and B changes sign every launch (every other pair with
        // `snapshotBeforeWait`). Without `snapshotBeforeWait`, an IN_KERNEL_FULL launch
        // on the other channel follows and must give the same result. With it, a copy of this
        // rank's receive slice is enqueued between the matmul and its wait, and
        // `staleSnapshots` counts the copies that differ from the slice after the wait.
        bool runImmediate(uint32_t launches, bool snapshotBeforeWait, uint32_t& staleSnapshots)
        {
            std::vector<hipblasLtBfloat16> gold, landed;
            for(uint32_t i = 0; i < launches; ++i)
            {
                const uint32_t channel = i % kCommChannels, slice = i % kRecvSlices;
                const uint32_t other = kCommChannels - 1 - channel;

                const void* const b = bFor(snapshotBeforeWait ? deferred_b_flipped(i) : i % 2 == 1);

                bool ok = expect(
                    "deferred matmul",
                    launch(
                        channel, slice, b, res.dD, HIPBLASLT_EXPERIMENTAL_A2A_COMPLETION_DEFERRED),
                    HIPBLAS_STATUS_SUCCESS);
                if(!launchedOnEveryRank(ok))
                    return false;
                if(snapshotBeforeWait)
                    ok = copyRecv(slice, snapshot.ptr) && ok;
                ok = expect("wait", wait(channel), HIPBLAS_STATUS_SUCCESS) && ok;
                ok = copyRecv(slice, afterWait[slice].ptr) && ok;
                if(!snapshotBeforeWait)
                    ok = expect("in-kernel matmul",
                                launch(other,
                                       other,
                                       b,
                                       referenceD.ptr,
                                       HIPBLASLT_EXPERIMENTAL_A2A_COMPLETION_IN_KERNEL_FULL),
                                HIPBLAS_STATUS_SUCCESS)
                         && ok;
                ok = sync() && ok;

                ok = check_recv(env, arg, res, i, gold, landed) && ok;
                ok = checkAfterWait(slice, i, nullptr, gold, landed) && ok;
                if(snapshotBeforeWait)
                    staleSnapshots
                        += sameBytes(snapshot.ptr, res.dRecv[slice], bytesRecv()) ? 0 : 1;
                else
                    ok = matchesReference(slice, other) && ok;

                if(!agreeOk(ok))
                {
                    hipblaslt_cerr << "error: rank " << env.rank << " failed launch " << i << "\n";
                    return false;
                }
            }
            return true;
        }

        // Both channels are in flight together, with local work between the launches and the
        // waits. The receive slices are never cleared.
        bool runInterleaved(uint32_t launches, bool reverseWaits)
        {
            if(!agreeOk(prepareLocalGemm()))
                return false;

            std::vector<hipblasLtBfloat16> gold, landed;
            for(uint32_t round = 0; round < launches / kCommChannels; ++round)
            {
                const int64_t     first            = int64_t(round) * kCommChannels;
                const void* const b                = bFor(deferred_b_flipped(first));
                void* const       d[kCommChannels] = {res.dD, secondD.ptr};

                bool ok = true;
                for(uint32_t c = 0; c < kCommChannels; ++c)
                    ok = expect(
                             "deferred matmul",
                             launch(c, c, b, d[c], HIPBLASLT_EXPERIMENTAL_A2A_COMPLETION_DEFERRED),
                             HIPBLAS_STATUS_SUCCESS)
                         && ok;
                ok = expect("local matmul", localGemm(b), HIPBLAS_STATUS_SUCCESS) && ok;
                if(!launchedOnEveryRank(ok))
                    return false;
                for(uint32_t i = 0; i < kCommChannels; ++i)
                {
                    const uint32_t c = reverseWaits ? kCommChannels - 1 - i : i;
                    ok               = expect("wait", wait(c), HIPBLAS_STATUS_SUCCESS) && ok;
                    ok               = copyRecv(c, afterWait[c].ptr) && ok;
                }
                ok = sync() && ok;

                for(uint32_t c = 0; c < kCommChannels; ++c)
                {
                    ok = check_recv(env, arg, res, first + c, gold, landed, d[c]) && ok;
                    ok = checkAfterWait(c, first + c, d[c], gold, landed) && ok;
                }

                if(!agreeOk(ok))
                {
                    hipblaslt_cerr << "error: rank " << env.rank << " failed round " << round
                                   << "\n";
                    return false;
                }
            }
            return true;
        }

        // The algo of the full-extent problem runs on an extent of kSkipShard rows per rank, below
        // one macro tile. D must equal that of an IN_KERNEL_FULL launch of the same algo on the
        // full extent.
        int runSkip()
        {
            std::vector<hipblasLtBfloat16> gold, landed;

            bool                  ok = expect("set the small extent",
                             setExtent(kSkipShard * int64_t(arg.a2a_world)),
                             HIPBLAS_STATUS_SUCCESS);
            const hipblasStatus_t matmul
                = launch(0, 0, res.dB, res.dD, HIPBLASLT_EXPERIMENTAL_A2A_COMPLETION_DEFERRED);
            if(!agreement.agree(ok && matmul == HIPBLAS_STATUS_SUCCESS, std::logical_and<>{}))
            {
                if(matmul != HIPBLAS_STATUS_SUCCESS)
                    hipblaslt_cout << "skipped: the deferred matmul on the small extent -> "
                                   << int(matmul) << "\n";
                return ok ? kRankChildSkipped : kRankChildFailed;
            }

            ok = expect("wait", wait(0), HIPBLAS_STATUS_SUCCESS);
            ok = sync() && ok;
            ok = flagsAllZero() && ok;
            ok = expect("restore the extent", setExtent(arg.a2a_extent), HIPBLAS_STATUS_SUCCESS)
                 && ok;
            ok = expect("in-kernel matmul",
                        launch(1,
                               1,
                               res.dB,
                               referenceD.ptr,
                               HIPBLASLT_EXPERIMENTAL_A2A_COMPLETION_IN_KERNEL_FULL),
                        HIPBLAS_STATUS_SUCCESS)
                 && ok;
            ok = sync() && ok;
            ok = check_recv(env, arg, res, 1, gold, landed, referenceD.ptr) && ok;
            if(ok && !sameBytes(res.dD, referenceD.ptr, bytesD()))
            {
                hipblaslt_cerr << "error: rank " << env.rank
                               << ": D of the small extent differs from the full-extent D\n";
                ok = false;
            }
            return agreeOk(ok) ? kRankChildPassed : kRankChildFailed;
        }

        // Calls the library must refuse while a deferred launch on channel 0 is pending.
        bool runRecords()
        {
            std::vector<hipblasLtBfloat16> gold, landed;
            hipStream_t                    otherStream = nullptr;
            CHECK_HIP_RC(hipStreamCreate(&otherStream));

            bool ok = expect(
                "deferred matmul",
                launch(0, 0, res.dB, res.dD, HIPBLASLT_EXPERIMENTAL_A2A_COMPLETION_DEFERRED),
                HIPBLAS_STATUS_SUCCESS);
            if(!launchedOnEveryRank(ok))
            {
                static_cast<void>(hipStreamDestroy(otherStream));
                return false;
            }
            ok = expect("wait on another stream",
                        hipblasLtExperimentalDeviceCommWait(res.handle, 0, 0, otherStream),
                        HIPBLAS_STATUS_INVALID_VALUE)
                 && ok;
            ok = expect("wait on a channel with nothing pending",
                        wait(1),
                        HIPBLAS_STATUS_INVALID_VALUE)
                 && ok;
            ok = expect(
                     "second deferred matmul on the channel",
                     launch(
                         0, 0, res.dB, secondD.ptr, HIPBLASLT_EXPERIMENTAL_A2A_COMPLETION_DEFERRED),
                     HIPBLAS_STATUS_INVALID_VALUE)
                 && ok;
            ok = expect("in-kernel matmul on the channel",
                        launch(0,
                               0,
                               res.dB,
                               secondD.ptr,
                               HIPBLASLT_EXPERIMENTAL_A2A_COMPLETION_IN_KERNEL_FULL),
                        HIPBLAS_STATUS_INVALID_VALUE)
                 && ok;
            ok = expect("wait", wait(0), HIPBLAS_STATUS_SUCCESS) && ok;
            ok = expect("second wait", wait(0), HIPBLAS_STATUS_INVALID_VALUE) && ok;
            ok = sync() && ok;
            ok = check_recv(env, arg, res, 0, gold, landed) && ok;
            if(!agreeOk(ok))
            {
                static_cast<void>(hipStreamDestroy(otherStream));
                return false;
            }

            ok = expect(
                "deferred matmul after the first wait",
                launch(1, 1, res.dB, res.dD, HIPBLASLT_EXPERIMENTAL_A2A_COMPLETION_DEFERRED),
                HIPBLAS_STATUS_SUCCESS);
            if(!launchedOnEveryRank(ok))
            {
                static_cast<void>(hipStreamDestroy(otherStream));
                return false;
            }
            ok = expect("wait after the first wait", wait(1), HIPBLAS_STATUS_SUCCESS) && ok;
            ok = sync() && ok;
            ok = check_recv(env, arg, res, 1, gold, landed) && ok;
            static_cast<void>(hipStreamDestroy(otherStream));
            return agreeOk(ok);
        }
    };

    inline int run_deferred_rank(const LauncherEnv&                      env,
                                 const Arguments&                        arg,
                                 RankResources&                          res,
                                 const hipblasLtMatmulHeuristicResult_t& heur,
                                 const CollectiveAgreement&              agreement,
                                 DeferredScenario                        scenario,
                                 uint32_t                                launches)
    {
        DeferredRank rank{env, arg, res, heur, agreement};
        if(!agreement.agree(rank.prepare(), std::logical_and<>{}))
            return kRankChildFailed;

        const bool snapshot      = deferred_env_set("A2A_DEFERRED_SNAPSHOT_BEFORE_WAIT");
        uint32_t   staleSnapshot = 0;
        bool       ok            = false;
        switch(scenario)
        {
        case DeferredScenario::Immediate:
            ok = rank.runImmediate(launches, snapshot, staleSnapshot);
            break;
        case DeferredScenario::Interleaved:
            ok = rank.runInterleaved(launches, false);
            break;
        case DeferredScenario::InterleavedReverse:
            ok = rank.runInterleaved(launches, true);
            break;
        case DeferredScenario::Records:
            ok = rank.runRecords();
            break;
        case DeferredScenario::Skip:
        {
            const int code = rank.runSkip();
            if(code == kRankChildSkipped)
                return code;
            ok = code == kRankChildPassed;
            break;
        }
        default:
            return kRankChildFailed;
        }

        ok = rank.flagsAllZero() && ok;
        if(!agreement.agree(ok, std::logical_and<>{}))
            return kRankChildFailed;

        if(snapshot && scenario == DeferredScenario::Immediate)
        {
            const uint32_t stale = agreement.agree(staleSnapshot, std::plus<>{});
            if(env.rank == 0)
                hipblaslt_cout << "snapshots differing from the final receive slice: " << stale
                               << " of " << launches * env.world << "\n";
            return stale > 0 ? kRankChildPassed : kRankChildFailed;
        }
        return kRankChildPassed;
    }
} // namespace hipblaslt_bench
