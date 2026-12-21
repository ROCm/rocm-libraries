// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

// Benchmark logic for the fused GEMM + all-to-all epilogue and prologue. One
// rank per process, started by an external launcher; identity and rendezvous
// come from the environment variables torchrun sets.

#include "allclose.hpp"
#include "benchmark_hooks.hpp"
#include "hipblaslt_arguments.hpp"
#include "hipblaslt_init.hpp"
#include "hipblaslt_ostream.hpp"
#include "multi_gpu.hpp"
#include "norm.hpp"

#include <hip/hip_runtime.h>
#if !defined(ROCM_ENABLE_EXPERIMENTAL_APIS) || !ROCM_ENABLE_EXPERIMENTAL_APIS
#error "a2a_bench.hpp needs roc::hipblaslt_experimental (ROCM_ENABLE_EXPERIMENTAL_APIS=1)"
#endif
#include <hipblaslt/hipblaslt-experimental.h>

#include <SdmaQueue.hpp>

#include <linux/mempolicy.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <exception>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace hipblaslt_bench
{
    constexpr size_t kWorkspaceSize = 128ull * 1024 * 1024;

    constexpr uint32_t kCommChannels = 2;

    constexpr uint32_t kRecvSlices = 2;

    constexpr int kSdmaRotateDefault = -1;

    // GemmA2A scatters D's leading features after the GEMM; A2AGemm gathers B
    // before it.
    enum class Collective
    {
        GemmA2A,
        A2AGemm,
        Unknown,
    };

    constexpr const char* kCollectiveGemmA2A = "gemm-a2a";
    constexpr const char* kCollectiveA2AGemm = "a2a-gemm";

    // An unset name selects GemmA2A.
    inline Collective parse_collective(const char* name)
    {
        if(name == nullptr || name[0] == '\0' || std::strcmp(name, kCollectiveGemmA2A) == 0)
            return Collective::GemmA2A;
        if(std::strcmp(name, kCollectiveA2AGemm) == 0)
            return Collective::A2AGemm;
        return Collective::Unknown;
    }

    inline const char* collective_name(Collective c)
    {
        switch(c)
        {
        case Collective::GemmA2A:
            return kCollectiveGemmA2A;
        case Collective::A2AGemm:
            return kCollectiveA2AGemm;
        case Collective::Unknown:
            break;
        }
        return "";
    }

    struct RankResources
    {
        Collective                              collective = Collective::GemmA2A;
        hipblasLtExperimentalA2ACompletionMode_t completion
            = HIPBLASLT_EXPERIMENTAL_A2A_COMPLETION_IN_KERNEL_FULL;
        hipblasLtHandle_t                       handle     = nullptr;
        hipblasLtExperimentalFusionDescriptor_t fused      = nullptr;
        hipblasLtMatmulDesc_t                   mm         = nullptr;
        hipblasLtMatrixLayout_t                 lay[4]     = {};
        hipblasLtMatmulPreference_t             pref       = nullptr;
        hipStream_t                             stream     = nullptr;
        void*                                   dA         = nullptr;
        void*                                   dB         = nullptr;
        void*                                   dC         = nullptr;
        void*                                   dD         = nullptr;
        void*                                   workspace  = nullptr;

        void* dRecv[kRecvSlices]                                                  = {};
        void* recvPtrs[kRecvSlices][HIPBLASLT_EXPERIMENTAL_DEVICE_COMM_MAX_WORLD] = {};

        // A2AGemm only. peerB[rank] aliases dB; the rest are IPC maps.
        bool                             stagingKeep = false;
        void*                            dGather    = nullptr;
        void*                            peerB[HIPBLASLT_EXPERIMENTAL_DEVICE_COMM_MAX_WORLD] = {};
        hipblasLtMatmulDesc_t            plainMm   = nullptr;
        hipblasLtMatmulHeuristicResult_t plainHeur = {};
        void*                            dRefB     = nullptr;
        void*                            dRefD     = nullptr;

        void* dFlags                                                 = nullptr;
        void* flagPtrs[HIPBLASLT_EXPERIMENTAL_DEVICE_COMM_MAX_WORLD] = {};

        hipblasLtExperimentalSdmaQueue_t queues[HIPBLASLT_EXPERIMENTAL_DEVICE_COMM_MAX_WORLD] = {};
        bool                             separateChannelQueues = false;
        hipblasLtExperimentalSdmaQueue_t channelQueues[HIPBLASLT_EXPERIMENTAL_DEVICE_COMM_MAX_WORLD]
            = {};
        std::vector<std::unique_ptr<TensileLite::Client::SdmaQueue>> ownedQueues;
        TcpRendezvous*                                               rendezvous = nullptr;

        RankResources()                                = default;
        RankResources(const RankResources&)            = delete;
        RankResources& operator=(const RankResources&) = delete;

        ~RankResources()
        {
            if(stream != nullptr)
                static_cast<void>(hipStreamSynchronize(stream));

            // recvPtrs[s][rank] aliases dRecv[s]; the rest are IPC maps.
            for(uint32_t s = 0; s < kRecvSlices; ++s)
                for(void* p : recvPtrs[s])
                    if(p != nullptr && p != dRecv[s])
                        static_cast<void>(hipIpcCloseMemHandle(p));
            for(void* p : peerB)
                if(p != nullptr && p != dB)
                    static_cast<void>(hipIpcCloseMemHandle(p));

            for(hipblasLtMatrixLayout_t l : lay)
                if(l != nullptr)
                    static_cast<void>(hipblasLtMatrixLayoutDestroy(l));
            if(pref != nullptr)
                static_cast<void>(hipblasLtMatmulPreferenceDestroy(pref));
            if(mm != nullptr)
                static_cast<void>(hipblasLtMatmulDescDestroy(mm));
            if(plainMm != nullptr)
                static_cast<void>(hipblasLtMatmulDescDestroy(plainMm));
            if(fused != nullptr)
                static_cast<void>(hipblasLtExperimentalFusionDestroy(fused));

            static_cast<void>(hipFree(dA));
            static_cast<void>(hipFree(dB));
            static_cast<void>(hipFree(dC));
            static_cast<void>(hipFree(dD));
            for(void* p : dRecv)
                static_cast<void>(hipFree(p));
            static_cast<void>(hipFree(dGather));
            static_cast<void>(hipFree(dRefB));
            static_cast<void>(hipFree(dRefD));
            static_cast<void>(hipFree(workspace));

            ownedQueues.clear();
            if(handle != nullptr)
                static_cast<void>(hipblasLtDestroy(handle));

            // The handle borrowed these; flagPtrs[rank] aliases dFlags.
            for(void* p : flagPtrs)
                if(p != nullptr && p != dFlags)
                    static_cast<void>(hipIpcCloseMemHandle(p));
            static_cast<void>(hipFree(dFlags));

            if(stream != nullptr)
                static_cast<void>(hipStreamDestroy(stream));
        }
    };

#define CHECK_HIP_RC(expr)                                                        \
    do                                                                            \
    {                                                                             \
        const hipError_t _e = (expr);                                             \
        if(_e != hipSuccess)                                                      \
        {                                                                         \
            hipblaslt_cerr << "error: " << #expr << " -> " << hipGetErrorString(_e) \
                           << "\n";                                                \
            return false;                                                         \
        }                                                                         \
    } while(0)

#define CHECK_LT_RC(expr)                                                         \
    do                                                                            \
    {                                                                             \
        const hipblasStatus_t _s = (expr);                                        \
        if(_s != HIPBLAS_STATUS_SUCCESS)                                          \
        {                                                                         \
            hipblaslt_cerr << "error: " << #expr << " -> " << int(_s) << "\n";      \
            return false;                                                         \
        }                                                                         \
    } while(0)

    // Sets the calling thread's memory policy to MPOL_PREFERRED on `device`'s NUMA
    // node, if it has one; threads created earlier, such as the HIP runtime's, keep
    // theirs. Warns if the node cannot be read or the kernel refuses.
    inline bool prefer_device_numa_node(int device)
    {
        char busId[64] = {};
        CHECK_HIP_RC(hipDeviceGetPCIBusId(busId, sizeof(busId), device));
        std::ifstream numaNode(std::string("/sys/bus/pci/devices/") + busId + "/numa_node");
        int           node = -1;
        if(!(numaNode >> node))
        {
            hipblaslt_cerr << "warning: cannot read " << busId
                           << "'s NUMA node; memory is not bound\n";
            return true;
        }
        if(node < 0)
            return true;

        std::vector<unsigned long> mask(node / 64 + 1);
        mask[node / 64] = 1ul << (node % 64);
        if(syscall(SYS_set_mempolicy, MPOL_PREFERRED, mask.data(), mask.size() * 64) != 0)
        {
            const int err = errno;
            hipblaslt_cerr << "warning: set_mempolicy(MPOL_PREFERRED, node " << node
                           << ") -> errno " << err
                           << "; memory is not bound (in a container, add --cap-add SYS_NICE)\n";
        }
        return true;
    }

    inline int64_t shard_of(const Arguments& arg)
    {
        return arg.a2a_extent / arg.a2a_world;
    }

    inline hipblasOperation_t a2a_op_a(const Arguments& arg)
    {
        return arg.transA == 'N' ? HIPBLAS_OP_N : HIPBLAS_OP_T;
    }

    // Integers in [-2, 2], a pure function of (rank, launch).
    inline std::vector<hipblasLtBfloat16>
        a2a_gemm_values(size_t count, uint32_t rank, int64_t launchIndex)
    {
        std::vector<hipblasLtBfloat16> values(count);
        uint64_t state = (uint64_t(rank) + 1) * 0x9E3779B97F4A7C15ull + uint64_t(launchIndex);
        for(hipblasLtBfloat16& v : values)
        {
            state = state * 6364136223846793005ull + 1442695040888963407ull;
            v     = hipblasLtBfloat16(float(int((state >> 33) % 5) - 2));
        }
        return values;
    }

    // Rank `rank`'s B for launch `launchIndex`, laid out [destination, token, k].
    inline std::vector<hipblasLtBfloat16>
        a2a_gemm_b(const Arguments& arg, uint32_t rank, int64_t launchIndex)
    {
        return a2a_gemm_values(size_t(arg.K[0]) * arg.N[0], rank, launchIndex);
    }

    // Writes this rank's B for the launch, and C when beta is nonzero, and poisons
    // the staging buffer.
    inline bool a2a_gemm_write_input(const LauncherEnv& env,
                                     const Arguments&   arg,
                                     RankResources&     res,
                                     int64_t            launchIndex)
    {
        const std::vector<hipblasLtBfloat16> b = a2a_gemm_b(arg, env.rank, launchIndex);
        CHECK_HIP_RC(hipMemcpy(res.dB, b.data(), b.size() * sizeof(b[0]), hipMemcpyHostToDevice));
        CHECK_HIP_RC(hipMemset(res.dGather, 0xC7, b.size() * sizeof(b[0])));
        if(arg.beta != 0.0)
        {
            const std::vector<hipblasLtBfloat16> c
                = a2a_gemm_values(size_t(arg.M[0]) * arg.N[0], env.rank, -2 - launchIndex);
            CHECK_HIP_RC(
                hipMemcpy(res.dC, c.data(), c.size() * sizeof(c[0]), hipMemcpyHostToDevice));
        }
        return true;
    }

    // D must equal a plain GEMM of A with `b`, and the same C.
    inline bool d_matches_plain_gemm(const LauncherEnv& env,
                                     const Arguments&   arg,
                                     RankResources&     res,
                                     const void*        b,
                                     int64_t            launchIndex)
    {
        const float alpha = 1.0f, beta = float(arg.beta);
        CHECK_LT_RC(hipblasLtMatmul(res.handle,
                                    res.plainMm,
                                    &alpha,
                                    res.dA,
                                    res.lay[0],
                                    b,
                                    res.lay[1],
                                    &beta,
                                    beta != 0.0f ? res.dC : res.dRefD,
                                    res.lay[2],
                                    res.dRefD,
                                    res.lay[3],
                                    &res.plainHeur.algo,
                                    res.workspace,
                                    kWorkspaceSize,
                                    res.stream));
        CHECK_HIP_RC(hipStreamSynchronize(res.stream));

        const size_t                   count = size_t(arg.M[0]) * arg.N[0];
        std::vector<hipblasLtBfloat16> fused(count), reference(count);
        CHECK_HIP_RC(
            hipMemcpy(fused.data(), res.dD, count * sizeof(fused[0]), hipMemcpyDeviceToHost));
        CHECK_HIP_RC(hipMemcpy(
            reference.data(), res.dRefD, count * sizeof(reference[0]), hipMemcpyDeviceToHost));

        size_t mismatches = 0, nonzero = 0;
        for(size_t i = 0; i < count; ++i)
        {
            mismatches += std::memcmp(&fused[i], &reference[i], sizeof(fused[i])) != 0;
            nonzero += float(reference[i]) != 0.0f;
        }
        if(nonzero == 0)
        {
            hipblaslt_cerr << "error: rank " << env.rank << " reference D is all zero\n";
            return false;
        }
        if(mismatches != 0)
            hipblaslt_cerr << "error: rank " << env.rank << " launch " << launchIndex << ": "
                           << mismatches << " of " << count << " D elements differ\n";
        return mismatches == 0;
    }

    // D must equal a plain GEMM of A with the gathered B, and the same C: K block s
    // of the gathered B is block `rank` of rank s's B. With stagingKeep the staging
    // buffer must hold the gathered B too.
    inline bool a2a_gemm_check(const LauncherEnv& env,
                               const Arguments&   arg,
                               RankResources&     res,
                               int64_t            launchIndex)
    {
        const size_t world = arg.a2a_world, n = arg.N[0], k = arg.K[0], kLocal = k / world;
        std::vector<hipblasLtBfloat16> gathered(k * n);
        for(uint32_t s = 0; s < world; ++s)
        {
            const std::vector<hipblasLtBfloat16> peer = a2a_gemm_b(arg, s, launchIndex);
            for(size_t t = 0; t < n; ++t)
                std::memcpy(gathered.data() + t * k + s * kLocal,
                            peer.data() + (size_t(env.rank) * n + t) * kLocal,
                            kLocal * sizeof(hipblasLtBfloat16));
        }

        size_t keptMismatches = 0;
        if(res.stagingKeep)
        {
            std::vector<hipblasLtBfloat16> landed(k * n);
            CHECK_HIP_RC(hipMemcpy(landed.data(),
                                   res.dGather,
                                   landed.size() * sizeof(landed[0]),
                                   hipMemcpyDeviceToHost));
            for(size_t i = 0; i < landed.size(); ++i)
                keptMismatches += std::memcmp(&landed[i], &gathered[i], sizeof(landed[i])) != 0;
            if(keptMismatches != 0)
                hipblaslt_cerr << "error: rank " << env.rank << " launch " << launchIndex << ": "
                               << keptMismatches << " of " << landed.size()
                               << " staging buffer elements differ\n";
        }
        CHECK_HIP_RC(hipMemcpy(res.dRefB,
                               gathered.data(),
                               gathered.size() * sizeof(hipblasLtBfloat16),
                               hipMemcpyHostToDevice));

        return d_matches_plain_gemm(env, arg, res, res.dRefB, launchIndex) && keptMismatches == 0;
    }

    inline bool fill_hpl(const LauncherEnv& env, const Arguments& arg, RankResources& res)
    {
        std::vector<hipblasLtBfloat16> hostA(size_t(arg.K[0]) * arg.M[0]);
        std::vector<hipblasLtBfloat16> hostB(size_t(arg.K[0]) * arg.N[0]);

        g_hipblaslt_seed = hipblaslt_rng_t(env.rank + 1);
        hipblaslt_seedrand();
        hipblaslt_init_hpl(hostA.data(), size_t(arg.K[0]), size_t(arg.M[0]), size_t(arg.K[0]));
        hipblaslt_init_hpl(hostB.data(), size_t(arg.K[0]), size_t(arg.N[0]), size_t(arg.K[0]));

        CHECK_HIP_RC(hipMemcpy(res.dA,
                               hostA.data(),
                               hostA.size() * sizeof(hipblasLtBfloat16),
                               hipMemcpyHostToDevice));
        CHECK_HIP_RC(hipMemcpy(res.dB,
                               hostB.data(),
                               hostB.size() * sizeof(hipblasLtBfloat16),
                               hipMemcpyHostToDevice));
        return true;
    }

    inline bool fill_operands(const LauncherEnv& env, const Arguments& arg, RankResources& res)
    {
        if(!arg.norm_check && !arg.allclose_check)
            return fill_hpl(env, arg, res);

        const std::vector<hipblasLtBfloat16> a
            = a2a_gemm_values(size_t(arg.K[0]) * arg.M[0], env.rank, -1);
        CHECK_HIP_RC(hipMemcpy(res.dA, a.data(), a.size() * sizeof(a[0]), hipMemcpyHostToDevice));
        if(res.collective == Collective::A2AGemm)
            return a2a_gemm_write_input(env, arg, res, 0);

        const std::vector<hipblasLtBfloat16> b = a2a_gemm_b(arg, env.rank, 0);
        CHECK_HIP_RC(hipMemcpy(res.dB, b.data(), b.size() * sizeof(b[0]), hipMemcpyHostToDevice));
        return true;
    }

    // Rank s hands peer p the feature shard [p*shard, (p+1)*shard) of all its
    // tokens, landing at recv_p[(s*tokens + t)*shard + fw] in slice
    // launchIndex % kRecvSlices. Both buffers are resized to one such block,
    // laid out [token, feature]. The gold is D, or dSource when given; the landed
    // data is read from recvBases[p] instead of the receive slice when given.
    inline bool check_recv(const LauncherEnv&              env,
                           const Arguments&                arg,
                           RankResources&                  res,
                           int64_t                         launchIndex,
                           std::vector<hipblasLtBfloat16>& gold,
                           std::vector<hipblasLtBfloat16>& landed,
                           const void*                     dSource   = nullptr,
                           void* const*                    recvBases = nullptr)
    {
        const void* const d = dSource != nullptr ? dSource : res.dD;
        const int64_t shard = shard_of(arg);
        const size_t  block = size_t(arg.N[0]) * shard;
        gold.resize(block);
        landed.resize(block);

        // Barrier before reading a peer's receive buffer.
        const uint8_t        here = 1;
        std::vector<uint8_t> group(env.world);
        if(res.rendezvous->allgather(&here, group.data(), sizeof(here)) != HIPBLAS_STATUS_SUCCESS)
        {
            hipblaslt_cerr << "error: allgather before the recv check failed\n";
            return false;
        }

        double normError = 0.0;
        size_t nonzero   = 0;
        bool   allClose  = true;
        for(uint32_t p = 0; p < arg.a2a_world; ++p)
        {
            CHECK_HIP_RC(hipMemcpy2D(gold.data(),
                                     size_t(shard) * sizeof(hipblasLtBfloat16),
                                     static_cast<const hipblasLtBfloat16*>(d) + p * shard,
                                     size_t(arg.M[0]) * sizeof(hipblasLtBfloat16),
                                     size_t(shard) * sizeof(hipblasLtBfloat16),
                                     size_t(arg.N[0]),
                                     hipMemcpyDeviceToHost));
            const void* const source
                = recvBases != nullptr ? recvBases[p] : res.recvPtrs[launchIndex % kRecvSlices][p];
            CHECK_HIP_RC(
                hipMemcpy(landed.data(),
                          static_cast<const hipblasLtBfloat16*>(source) + size_t(env.rank) * block,
                          block * sizeof(hipblasLtBfloat16),
                          hipMemcpyDeviceToHost));

            for(size_t i = 0; i < block; ++i)
                if(float(gold[i]) != 0.0f)
                    ++nonzero;

            // allclose_check_general reports the tightest pair this block passes,
            // or 1 when none does.
            double atol = 1.0, rtol = 1.0;
            allClose = allclose_check_general(
                           'F', shard, arg.N[0], shard, gold.data(), landed.data(), atol, rtol)
                       && allClose;

            const double e = std::abs(
                norm_check_general('F', shard, arg.N[0], shard, gold.data(), landed.data()));
            if(e > normError)
                normError = e;
        }

        if(nonzero == 0)
        {
            hipblaslt_cerr << "error: rank " << env.rank << " exported an all-zero D\n";
            return false;
        }
        if(normError != 0.0 || !allClose)
            hipblaslt_cerr << "error: rank " << env.rank << " recv norm error=" << normError
                           << " allclose=" << (allClose ? "yes" : "no") << "\n";
        return normError == 0.0 && allClose;
    }

    // D must equal a plain GEMM of A and B, and each peer must hold its shard of D.
    inline bool gemm_a2a_check(const LauncherEnv&              env,
                               const Arguments&                arg,
                               RankResources&                  res,
                               int64_t                         launchIndex,
                               std::vector<hipblasLtBfloat16>& gold,
                               std::vector<hipblasLtBfloat16>& landed)
    {
        const bool computed = d_matches_plain_gemm(env, arg, res, res.dB, launchIndex);
        return check_recv(env, arg, res, launchIndex, gold, landed) && computed;
    }

    // Reports only the local outcome. directMask: that of TensileLite's sdmaQueuePlan.
    inline bool setup_rank_resources(const LauncherEnv& env,
                                     const Arguments&   arg,
                                     RankResources&     res,
                                     int                sdmaRotate,
                                     uint32_t           directMask)
    {
        CHECK_HIP_RC(hipSetDevice(env.local_rank));
        CHECK_HIP_RC(hipStreamCreate(&res.stream));

        const size_t bytesA    = size_t(arg.K[0]) * arg.M[0] * sizeof(hipblasLtBfloat16);
        const size_t bytesB    = size_t(arg.K[0]) * arg.N[0] * sizeof(hipblasLtBfloat16);
        const size_t bytesD    = size_t(arg.M[0]) * arg.N[0] * sizeof(hipblasLtBfloat16);
        const size_t bytesRecv = size_t(arg.a2a_world) * arg.N[0] * shard_of(arg)
                                 * sizeof(hipblasLtBfloat16);

        CHECK_HIP_RC(hipMalloc(&res.dA, bytesA));
        CHECK_HIP_RC(hipMalloc(&res.dB, bytesB));
        CHECK_HIP_RC(hipMalloc(&res.dC, bytesD));
        CHECK_HIP_RC(hipMalloc(&res.dD, bytesD));
        CHECK_HIP_RC(hipMalloc(&res.workspace, kWorkspaceSize));
        const bool verify = arg.norm_check || arg.allclose_check;
        if(verify)
            CHECK_HIP_RC(hipMalloc(&res.dRefD, bytesD));
        if(res.collective == Collective::A2AGemm)
        {
            CHECK_HIP_RC(hipMalloc(&res.dGather, bytesB));
            if(verify)
                CHECK_HIP_RC(hipMalloc(&res.dRefB, bytesB));
        }
        else
        {
            for(void*& p : res.dRecv)
            {
                CHECK_HIP_RC(hipMalloc(&p, bytesRecv));
                CHECK_HIP_RC(hipMemset(p, 0, bytesRecv));
            }
        }

        // Fine-grained: peers write it (copy engines or kernel stores) while this device polls.
        size_t bytesFlags = 0;
        CHECK_LT_RC(hipblasLtExperimentalDeviceCommFlagBytes(kCommChannels, &bytesFlags));
        CHECK_HIP_RC(hipExtMallocWithFlags(&res.dFlags, bytesFlags, hipDeviceMallocFinegrained));
        CHECK_HIP_RC(hipMemset(res.dFlags, 0, bytesFlags));
        CHECK_HIP_RC(hipDeviceSynchronize());

        try
        {
            namespace TC             = TensileLite::Client;
            const uint32_t   srcNode = TC::sdmaNodeIdForDevice(env.local_rank);
            std::vector<int> ranks(arg.a2a_world);
            for(uint32_t j = 0; j < arg.a2a_world; ++j)
                ranks[j] = int(j);
            const size_t engines = TC::sdmaRecommendedEngineCount(int(env.local_rank), ranks);
            for(auto* set : {&res.queues, &res.channelQueues})
            {
                if(set == &res.channelQueues && !res.separateChannelQueues)
                    break;
                for(const TC::SdmaQueuePlan& p :
                    TC::sdmaQueuePlan(ranks, int(env.rank), directMask, engines))
                {
                    const uint32_t dstNode
                        = p.peer == env.rank ? srcNode : TC::sdmaNodeIdForDevice(int(p.peer));
                    res.ownedQueues.push_back(std::make_unique<TC::SdmaQueue>(
                        srcNode, TC::sdmaPlanEngine(srcNode, dstNode, p, sdmaRotate)));
                    const HsaQueueResource& q = res.ownedQueues.back()->queueResource();
                    (*set)[p.peer]            = {res.ownedQueues.back()->ringBase(),
                                                 (void*)q.Queue_read_ptr_aql,
                                                 (void*)q.Queue_write_ptr_aql,
                                                 (void*)q.Queue_DoorBell_aql};
                }
            }
        }
        catch(const std::exception& e)
        {
            hipblaslt_cerr << "error: cannot create an SDMA queue (" << e.what() << ")\n";
            return false;
        }

        CHECK_LT_RC(hipblasLtCreate(&res.handle));
        return true;
    }

    inline bool setup_rank(const LauncherEnv& env,
                           const Arguments&   arg,
                           RankResources&     res,
                           int                sdmaRotate = kSdmaRotateDefault)
    {
        int mine[3] = {};
        CHECK_HIP_RC(
            hipDeviceGetAttribute(&mine[0], hipDeviceAttributePciDomainId, env.local_rank));
        CHECK_HIP_RC(hipDeviceGetAttribute(&mine[1], hipDeviceAttributePciBusId, env.local_rank));
        CHECK_HIP_RC(
            hipDeviceGetAttribute(&mine[2], hipDeviceAttributePciDeviceId, env.local_rank));
        int peerPci[HIPBLASLT_EXPERIMENTAL_DEVICE_COMM_MAX_WORLD][3] = {};
        if(res.rendezvous->allgather(mine, peerPci, sizeof(mine)) != HIPBLAS_STATUS_SUCCESS)
        {
            hipblaslt_cerr << "error: allgather of the PCI addresses failed\n";
            return false;
        }
        hipblasLtExperimentalPeerRelation_t relation[HIPBLASLT_EXPERIMENTAL_DEVICE_COMM_MAX_WORLD]
            = {};
        for(uint32_t j = 0; j < env.world; ++j)
            relation[j] = j == env.rank ? HIPBLASLT_EXPERIMENTAL_PEER_SELF
                          : std::memcmp(peerPci[j], mine, sizeof(mine)) == 0
                              ? HIPBLASLT_EXPERIMENTAL_PEER_SAME_CARD
                              : HIPBLASLT_EXPERIMENTAL_PEER_SAME_NODE;

        hipDeviceProp_t prop;
        CHECK_HIP_RC(hipGetDeviceProperties(&prop, env.local_rank));
        uint32_t directMask = 0;
        if(std::string(prop.gcnArchName).find("gfx1250") != std::string::npos)
            for(uint32_t j = 0; j < env.world; ++j)
                if(relation[j] != HIPBLASLT_EXPERIMENTAL_PEER_SAME_NODE)
                    directMask |= 1u << j;

        const bool ready = setup_rank_resources(env, arg, res, sdmaRotate, directMask);
        if(!make_agreement(*res.rendezvous, env.world).agree(ready, std::logical_and<>{}))
        {
            hipblaslt_cerr << "error: rank-local setup failed on at least one rank\n";
            return false;
        }

        if(!exchange_ipc_pointers(env, *res.rendezvous, res.dFlags, res.flagPtrs))
            return false;

        CHECK_LT_RC(hipblasLtExperimentalSetDeviceComm_v2(
            res.handle, env.rank, env.world, kCommChannels, res.flagPtrs, relation));

        const bool a2aGemm = res.collective == Collective::A2AGemm;
        if(a2aGemm)
        {
            if(!exchange_ipc_pointers(env, *res.rendezvous, res.dB, res.peerB))
                return false;
        }
        else
        {
            for(uint32_t s = 0; s < kRecvSlices; ++s)
                if(!exchange_ipc_pointers(env, *res.rendezvous, res.dRecv[s], res.recvPtrs[s]))
                    return false;
        }

        CHECK_LT_RC(hipblasLtExperimentalFusionCreate(&res.fused));
        if(a2aGemm)
        {
            CHECK_LT_RC(hipblasLtExperimentalFusionAddPrologue(
                res.fused, HIPBLASLT_EXPERIMENTAL_FUSEABLE_PROLOGUE_A2A_PREFIX));
            CHECK_LT_RC(hipblasLtExperimentalFusionSetAttribute(
                res.fused,
                HIPBLASLT_EXPERIMENTAL_FUSION_A2A_PEER_B_PTRS,
                res.peerB,
                arg.a2a_world * sizeof(res.peerB[0])));
            CHECK_LT_RC(hipblasLtExperimentalFusionSetAttribute(
                res.fused,
                HIPBLASLT_EXPERIMENTAL_FUSION_A2A_STAGING_BUFFER,
                &res.dGather,
                sizeof(res.dGather)));
            const uint32_t keep = res.stagingKeep ? 1u : 0u;
            CHECK_LT_RC(hipblasLtExperimentalFusionSetAttribute(
                res.fused, HIPBLASLT_EXPERIMENTAL_FUSION_A2A_STAGING_KEEP, &keep, sizeof(keep)));
        }
        else
        {
            CHECK_LT_RC(hipblasLtExperimentalFusionAddEpilogue(
                res.fused, HIPBLASLT_EXPERIMENTAL_FUSEABLE_EPILOGUE_A2A_PREFIX));
            CHECK_LT_RC(hipblasLtExperimentalFusionSetAttribute(
                res.fused,
                HIPBLASLT_EXPERIMENTAL_FUSION_A2A_RECV_PTRS,
                res.recvPtrs[0],
                arg.a2a_world * sizeof(res.recvPtrs[0][0])));
        }
        CHECK_LT_RC(
            hipblasLtExperimentalFusionSetAttribute(res.fused,
                                                    HIPBLASLT_EXPERIMENTAL_FUSION_A2A_SDMA_QUEUES,
                                                    res.queues,
                                                    arg.a2a_world * sizeof(res.queues[0])));
        CHECK_LT_RC(
            hipblasLtExperimentalFusionSetAttribute(res.fused,
                                                    HIPBLASLT_EXPERIMENTAL_FUSION_A2A_EXTENT,
                                                    &arg.a2a_extent,
                                                    sizeof(arg.a2a_extent)));
        CHECK_LT_RC(hipblasLtExperimentalFusionSetAttribute(
            res.fused,
            HIPBLASLT_EXPERIMENTAL_FUSION_A2A_COMPLETION_MODE,
            &res.completion,
            sizeof(res.completion)));

        const hipblasOperation_t opA = a2a_op_a(arg);
        if(opA == HIPBLAS_OP_N)
            CHECK_LT_RC(hipblasLtMatrixLayoutCreate(
                &res.lay[0], HIP_R_16BF, arg.M[0], arg.K[0], arg.M[0]));
        else
            CHECK_LT_RC(hipblasLtMatrixLayoutCreate(
                &res.lay[0], HIP_R_16BF, arg.K[0], arg.M[0], arg.K[0]));
        CHECK_LT_RC(hipblasLtMatrixLayoutCreate(
            &res.lay[1], HIP_R_16BF, arg.K[0], arg.N[0], arg.K[0]));
        CHECK_LT_RC(hipblasLtMatrixLayoutCreate(
            &res.lay[2], HIP_R_16BF, arg.M[0], arg.N[0], arg.M[0]));
        CHECK_LT_RC(hipblasLtMatrixLayoutCreate(
            &res.lay[3], HIP_R_16BF, arg.M[0], arg.N[0], arg.M[0]));

        CHECK_LT_RC(hipblasLtMatmulDescCreate(&res.mm, HIPBLAS_COMPUTE_32F, HIP_R_32F));
        const hipblasOperation_t opN = HIPBLAS_OP_N;
        CHECK_LT_RC(hipblasLtMatmulDescSetAttribute(
            res.mm, HIPBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA)));
        CHECK_LT_RC(hipblasLtMatmulDescSetAttribute(
            res.mm, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
        CHECK_LT_RC(hipblasLtMatmulDescSetAttribute(
            res.mm,
            a2aGemm ? HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_PROLOGUE
                    : HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_EPILOGUE,
            &res.fused,
            sizeof(res.fused)));

        CHECK_LT_RC(hipblasLtMatmulPreferenceCreate(&res.pref));
        CHECK_LT_RC(hipblasLtMatmulPreferenceSetAttribute(
            res.pref,
            HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
            &kWorkspaceSize,
            sizeof(kWorkspaceSize)));

        if(arg.norm_check || arg.allclose_check)
        {
            CHECK_LT_RC(hipblasLtMatmulDescCreate(&res.plainMm, HIPBLAS_COMPUTE_32F, HIP_R_32F));
            CHECK_LT_RC(hipblasLtMatmulDescSetAttribute(
                res.plainMm, HIPBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA)));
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
                hipblaslt_cerr << "error: no plain GEMM solution for the reference\n";
                return false;
            }
        }

        return fill_operands(env, arg, res);
    }

    inline hipblasStatus_t
        select_algo(RankResources& res, hipblasLtMatmulHeuristicResult_t& heur, int& algoCount)
    {
        algoCount = 0;
        return hipblasLtMatmulAlgoGetHeuristic(res.handle,
                                               res.mm,
                                               res.lay[0],
                                               res.lay[1],
                                               res.lay[2],
                                               res.lay[3],
                                               res.pref,
                                               1,
                                               &heur,
                                               &algoCount);
    }

    // Successive launches alternate the communicator's flag regions. A deferred
    // matmul is followed at once by its wait.
    inline auto make_launch(RankResources&                          res,
                            const hipblasLtMatmulHeuristicResult_t& heur,
                            uint32_t&                               launchCount,
                            hipblasStatus_t&                        lastStatus,
                            float                                   beta)
    {
        return [&res, &heur, &launchCount, &lastStatus, beta](int64_t) {
            const float    alpha   = 1.0f;
            const uint32_t channel = launchCount++ % kCommChannels;

            const hipblasStatus_t attrStatus = hipblasLtExperimentalFusionSetAttribute(
                res.fused, HIPBLASLT_EXPERIMENTAL_FUSION_COMM_CHANNEL, &channel, sizeof(channel));
            if(attrStatus != HIPBLAS_STATUS_SUCCESS)
            {
                lastStatus = attrStatus;
                return;
            }

            const hipblasStatus_t status = hipblasLtMatmul(res.handle,
                                                           res.mm,
                                                           &alpha,
                                                           res.dA,
                                                           res.lay[0],
                                                           res.dB,
                                                           res.lay[1],
                                                           &beta,
                                                           res.dC,
                                                           res.lay[2],
                                                           res.dD,
                                                           res.lay[3],
                                                           &heur.algo,
                                                           res.workspace,
                                                           kWorkspaceSize,
                                                           res.stream);
            if(status != HIPBLAS_STATUS_SUCCESS)
            {
                lastStatus = status;
                return;
            }

            if(res.completion == HIPBLASLT_EXPERIMENTAL_A2A_COMPLETION_DEFERRED)
            {
                const hipblasStatus_t waitStatus
                    = hipblasLtExperimentalDeviceCommWait(res.handle, channel, res.stream);
                if(waitStatus != HIPBLAS_STATUS_SUCCESS)
                    lastStatus = waitStatus;
            }
        };
    }
} // namespace hipblaslt_bench
