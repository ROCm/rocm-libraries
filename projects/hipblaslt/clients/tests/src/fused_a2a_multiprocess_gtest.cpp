// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Multi-process coverage of the fused-A2A path. Each rank is a separate
// process, so the peers reach each other through hipIpcOpenMemHandle, which the
// ranks of a single process never do.
//
// The suffix on each suite name is the ctest category token.

#include "a2a_bench.hpp"
#include "fused_a2a_deferred_child.hpp"
#include "testing_multi_gpu.hpp"

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include <signal.h>
#include <sys/prctl.h>

#include <cstdlib>
#include <cstring>
#include <string>
#include <tuple>
#include <vector>

namespace
{
    constexpr uint32_t kLaunches       = 4;
    constexpr int      kRankTimeoutSec = 180;

    constexpr uint32_t kRankChildDefaultLaunches = 1;

    // Largest MacroTile0 the fused path admits; the other is 128.
    constexpr int64_t kFusedA2AMaxMacroTile0 = 256;

    // Every world moves the same per-rank shard and keeps the same local tail, so
    // only M grows with the world. Both are whole tiles for either admitted
    // MacroTile0, which makes the GemmA2AShape predicate hold for every world. At 2
    // ranks this is the 4096 x 256 x 1024 problem with a 2048 extent.
    constexpr int64_t kFusedA2AShardFeatures = 1024;
    constexpr int64_t kFusedA2ALocalFeatures = 2048;
    constexpr int64_t kFusedA2ATokens        = 256;
    constexpr int64_t kFusedA2AContractBound = 1024;

    struct FusedA2AShape
    {
        int64_t features;
        int64_t extent;
    };

    FusedA2AShape fused_a2a_shape_for_world(uint32_t world)
    {
        const int64_t extent = kFusedA2AShardFeatures * int64_t(world);
        return {extent + kFusedA2ALocalFeatures, extent};
    }

    using hipblaslt_bench::Collective;
    using hipblaslt_bench::collective_name;
    using hipblaslt_bench::parse_collective;

    // A2AGemm: only K grows with the world; at 2 ranks this is 1024 x 512 x 1024.
    constexpr int64_t kA2AGemmFeatures   = 1024;
    constexpr int64_t kA2AGemmTokens     = 512;
    constexpr int64_t kA2AGemmBlockBound = 512;

    // Largest DepthU * A2ASubRounds the A2AGemm path is tuned with.
    constexpr int64_t kA2AGemmMaxBoundStep = 128;

    int64_t a2a_gemm_bound_for_world(uint32_t world)
    {
        return kA2AGemmBlockBound * int64_t(world);
    }

    // {tokens, K per rank, largest world} of the staging-keep problems: the shape
    // above, a row count the tail work-groups do not divide over more tiles than a
    // gfx950 has CUs, one row per tail work-group, and fewer rows than a
    // work-group has waves.
    struct A2AGemmShape
    {
        int64_t  tokens;
        int64_t  blockBound;
        uint32_t maxWorld;
    };
    constexpr A2AGemmShape kStagingKeepShapes[]
        = {{kA2AGemmTokens, kA2AGemmBlockBound, 8}, {16768, 384, 4}, {128, 40960, 8}, {2, 512, 8}};

    int64_t env_or(const char* name, int64_t fallback)
    {
        const char* v = std::getenv(name);
        return v ? std::atoll(v) : fallback;
    }

    uint32_t rank_child_launches()
    {
        if(const char* v = std::getenv("A2A_LAUNCHES"))
        {
            const int parsed = std::atoi(v);
            if(parsed > 0)
                return uint32_t(parsed);
        }
        return kRankChildDefaultLaunches;
    }

    Arguments rank_child_arguments(const hipblaslt_bench::LauncherEnv& env, Collective collective)
    {
        Arguments arg;
        arg.init();
        const char* transA = std::getenv("A2A_TRANS_A");
        arg.transA         = transA != nullptr && transA[0] == 'N' ? 'N' : 'T';
        arg.norm_check     = 1;
        if(collective == Collective::GemmA2A && arg.transA == 'N')
        {
            // The A2AGemm problem below with M and K swapped; every feature is exchanged.
            arg.M[0]       = a2a_gemm_bound_for_world(env.world);
            arg.N[0]       = kA2AGemmTokens;
            arg.K[0]       = kA2AGemmFeatures;
            arg.a2a_extent = arg.M[0];
            arg.a2a_world  = uint8_t(env.world);
            return arg;
        }
        if(collective == Collective::A2AGemm)
        {
            arg.M[0]       = kA2AGemmFeatures;
            arg.N[0]       = env_or("A2A_TOKENS", kA2AGemmTokens);
            arg.K[0]       = env_or("A2A_BLOCK_BOUND", kA2AGemmBlockBound) * int64_t(env.world);
            arg.a2a_extent = arg.K[0];
            arg.a2a_world  = uint8_t(env.world);
            arg.beta       = 2.0;
            return arg;
        }

        const FusedA2AShape shape = fused_a2a_shape_for_world(env.world);
        arg.M[0]       = shape.features;
        arg.N[0]       = kFusedA2ATokens;
        arg.K[0]       = kFusedA2AContractBound;
        arg.a2a_extent = shape.extent;
        arg.a2a_world  = uint8_t(env.world);
        return arg;
    }

    HSA_ENGINE_ID gfx(uint32_t major, uint32_t minor, uint32_t stepping)
    {
        HSA_ENGINE_ID id{};
        id.ui32.Major    = major;
        id.ui32.Minor    = minor;
        id.ui32.Stepping = stepping;
        return id;
    }
} // namespace

namespace hipblaslt_bench
{
    // One rank of the tests below, run as the --a2a-rank-child role.
    int run_rank_child()
    try
    {
        // SIGKILL once the spawning test process is gone.
        prctl(PR_SET_PDEATHSIG, SIGKILL);

        const LauncherEnv env = read_launcher_env();

        const char*      collectiveName = std::getenv("A2A_COLLECTIVE");
        const Collective collective     = parse_collective(collectiveName);
        if(collective == Collective::Unknown)
        {
            hipblaslt_cerr << "error: unknown collective " << collectiveName << "\n";
            return kRankChildFailed;
        }

        const char*            scenarioName = std::getenv("A2A_DEFERRED_SCENARIO");
        const DeferredScenario scenario     = parse_deferred_scenario(scenarioName);
        if(scenario == DeferredScenario::Unknown
           || (scenario != DeferredScenario::None && collective != Collective::GemmA2A))
        {
            hipblaslt_cerr << "error: unusable A2A_DEFERRED_SCENARIO " << scenarioName << "\n";
            return kRankChildFailed;
        }

        const Arguments arg = rank_child_arguments(env, collective);

        TcpRendezvous rendezvous(env, kRendezvousTimeoutSec);

        if(!join_group(env, rendezvous, HIPBLASLT_EXPERIMENTAL_DEVICE_COMM_MAX_WORLD))
            return kRankChildSkipped;

        const CollectiveAgreement agreement = make_agreement(rendezvous, env.world);

        RankResources res;
        res.rendezvous = &rendezvous;
        res.collective = collective;
        res.stagingKeep = std::getenv("A2A_STAGING_KEEP") != nullptr;
        if(scenario != DeferredScenario::None)
            res.completion = HIPBLASLT_EXPERIMENTAL_A2A_COMPLETION_DEFERRED;
        res.separateChannelQueues = scenario == DeferredScenario::Interleaved
                                    || scenario == DeferredScenario::InterleavedReverse;
        if(!setup_rank(env, arg, res))
            return kRankChildFailed;

        hipblasLtMatmulHeuristicResult_t heur{};
        int                              algoCount  = 0;
        const hipblasStatus_t            algoStatus = select_algo(res, heur, algoCount);
        if(!agreement.agree(algoStatus == HIPBLAS_STATUS_SUCCESS, std::logical_and<>{}))
        {
            if(algoStatus != HIPBLAS_STATUS_SUCCESS)
                hipblaslt_cerr << "error: hipblasLtMatmulAlgoGetHeuristic -> " << int(algoStatus)
                               << "\n";
            return kRankChildFailed;
        }

        if(!agreement.agree(algoCount > 0, std::logical_and<>{}))
        {
            bool inKernelFound = false;
            if(scenario != DeferredScenario::None)
            {
                const hipblasLtExperimentalA2ACompletionMode_t mode
                    = HIPBLASLT_EXPERIMENTAL_A2A_COMPLETION_IN_KERNEL_FULL;
                hipblasLtMatmulHeuristicResult_t inKernelHeur{};
                int                              inKernelCount = 0;
                inKernelFound
                    = hipblasLtExperimentalFusionSetAttribute(
                          res.fused,
                          HIPBLASLT_EXPERIMENTAL_FUSION_A2A_COMPLETION_MODE,
                          &mode,
                          sizeof(mode))
                          == HIPBLAS_STATUS_SUCCESS
                      && select_algo(res, inKernelHeur, inKernelCount) == HIPBLAS_STATUS_SUCCESS
                      && inKernelCount > 0;
            }
            if(agreement.agree(inKernelFound, std::logical_or<>{}))
            {
                hipblaslt_cerr << "error: IN_KERNEL_FULL finds a solution and DEFERRED does not\n";
                return kRankChildFailed;
            }
            hipblaslt_cout << "skipped: no fused GEMM+A2A solution in the loaded library\n";
            return kRankChildSkipped;
        }

        uint32_t                       launchCount = 0;
        hipblasStatus_t                lastStatus  = HIPBLAS_STATUS_SUCCESS;
        std::vector<hipblasLtBfloat16> gold, landed;
        auto           launch   = make_launch(res, heur, launchCount, lastStatus, float(arg.beta));
        const uint32_t launches = rank_child_launches();

        if(scenario != DeferredScenario::None)
            return run_deferred_rank(env, arg, res, heur, agreement, scenario, launches);

        if(collective == Collective::A2AGemm)
        {
            bool verified = true;
            for(uint32_t i = 0; i < launches && verified; ++i)
            {
                const bool written = a2a_gemm_write_input(env, arg, res, int64_t(i));
                if(!agreement.agree(written, std::logical_and<>{}))
                    return kRankChildFailed;

                launch(int64_t(i));

                const bool synced  = hipStreamSynchronize(res.stream) == hipSuccess;
                const bool correct = synced && a2a_gemm_check(env, arg, res, int64_t(i));
                const bool ok      = correct && lastStatus == HIPBLAS_STATUS_SUCCESS;
                if(!ok)
                    hipblaslt_cerr << "error: rank " << env.rank << " failed launch " << i << "\n";
                verified = agreement.agree(ok, std::logical_and<>{});
            }
            return verified ? kRankChildPassed : kRankChildFailed;
        }

        const size_t recvBytes
            = size_t(arg.a2a_world) * arg.N[0] * shard_of(arg) * sizeof(hipblasLtBfloat16);

        // A failed launch still runs the rest of the iteration.
        bool verified = true;
        bool cleared  = true;
        for(uint32_t i = 0; i < launches && verified; ++i)
        {
            const uint32_t slice  = i % kRecvSlices;
            const bool     sliced = hipblasLtExperimentalFusionSetAttribute(
                                    res.fused,
                                    HIPBLASLT_EXPERIMENTAL_FUSION_A2A_RECV_PTRS,
                                    res.recvPtrs[slice],
                                    arg.a2a_world * sizeof(res.recvPtrs[slice][0]))
                                == HIPBLAS_STATUS_SUCCESS;

            launch(int64_t(i));

            const bool synced          = hipStreamSynchronize(res.stream) == hipSuccess;
            const bool landedCorrectly = gemm_a2a_check(env, arg, res, i, gold, landed);
            const bool ok              = cleared && sliced && synced && landedCorrectly
                            && lastStatus == HIPBLAS_STATUS_SUCCESS;
            if(!ok)
                hipblaslt_cerr << "error: rank " << env.rank << " failed launch " << i << "\n";

            verified = agreement.agree(ok, std::logical_and<>{});

            // Clears this launch's recv slice ahead of its next use.
            cleared = hipMemsetAsync(res.dRecv[slice], 0, recvBytes, res.stream) == hipSuccess;
        }

        return verified ? kRankChildPassed : kRankChildFailed;
    }
    catch(const std::exception& e)
    {
        hipblaslt_cerr << "error: " << e.what() << "\n";
        return kRankChildFailed;
    }
} // namespace hipblaslt_bench

// Worlds every fused collective is swept over, one GPU per rank. A host with
// fewer devices skips a world rather than failing it.
constexpr uint32_t kFusedWorlds[] = {2, 3, 4, 5, 6, 7, 8};

// Collectives the multi-process sweep runs.
constexpr Collective kFusedCollectives[] = {Collective::GemmA2A, Collective::A2AGemm};

TEST(FusedA2ACollective_smoke, NamesRoundTrip)
{
    EXPECT_EQ(parse_collective(nullptr), Collective::GemmA2A);
    EXPECT_EQ(parse_collective(""), Collective::GemmA2A);
    EXPECT_EQ(parse_collective(collective_name(Collective::GemmA2A)), Collective::GemmA2A);
    EXPECT_EQ(parse_collective(collective_name(Collective::A2AGemm)), Collective::A2AGemm);
    EXPECT_EQ(parse_collective("bias"), Collective::Unknown);
}

TEST(FusedA2AWorldShape_smoke, EveryWorldFrom2To8FitsTheA2AGemmShape)
{
    for(uint32_t world : kFusedWorlds)
    {
        const int64_t k        = a2a_gemm_bound_for_world(world);
        const int64_t rowBytes = (k / int64_t(world)) * int64_t(sizeof(hipblasLtBfloat16));
        EXPECT_EQ(k % (kA2AGemmMaxBoundStep * int64_t(world)), 0) << "world " << world;
        EXPECT_LE(rowBytes / 16, int64_t{1} << 14) << "world " << world;
        EXPECT_EQ(rowBytes % 128, 0) << "world " << world;
    }

    EXPECT_EQ(a2a_gemm_bound_for_world(2), 1024);
}

TEST(FusedA2AWorldShape_smoke, EveryStagingKeepShapeIsALegalA2AGemmProblem)
{
    for(const A2AGemmShape& shape : kStagingKeepShapes)
    {
        const int64_t rowBytes = shape.blockBound * int64_t(sizeof(hipblasLtBfloat16));
        EXPECT_EQ(shape.blockBound % kA2AGemmMaxBoundStep, 0) << shape.blockBound;
        EXPECT_LE(rowBytes / 16, int64_t{1} << 14) << shape.blockBound;
        EXPECT_EQ(rowBytes % 128, 0) << shape.blockBound;
    }
}

// One rule has to give a legal fused-A2A problem at every world, with the same
// shard per rank and the same local tail.
TEST(FusedA2AWorldShape_smoke, EveryWorldFrom2To8IsTileDivisible)
{
    for(uint32_t world : kFusedWorlds)
    {
        const FusedA2AShape shape = fused_a2a_shape_for_world(world);
        const int64_t       tile  = kFusedA2AMaxMacroTile0;
        EXPECT_EQ(shape.extent % (tile * int64_t(world)), 0) << "world " << world;
        EXPECT_EQ(shape.features % tile, 0) << "world " << world;
        EXPECT_EQ(shape.extent / int64_t(world), kFusedA2AShardFeatures) << "world " << world;
        EXPECT_EQ(shape.features - shape.extent, kFusedA2ALocalFeatures) << "world " << world;
    }

    const FusedA2AShape two = fused_a2a_shape_for_world(2);
    EXPECT_EQ(two.features, 4096);
    EXPECT_EQ(two.extent, 2048);
}

TEST(FusedA2ASdmaEngine_smoke, RotateWalksTheEvenXgmiEngines)
{
    using TensileLite::Client::sdmaRotateEngine;
    EXPECT_EQ(sdmaRotateEngine(4, 0, 14), 4u);
    EXPECT_EQ(sdmaRotateEngine(2, -1, 14), 14u);
    EXPECT_EQ(sdmaRotateEngine(14, 1, 14), 2u);
    EXPECT_THROW(sdmaRotateEngine(3, -1, 14), std::runtime_error);
}

TEST(FusedA2ASdmaEngine_smoke, RotateRejectsOddAndPcieEnginesAtAnyRotate)
{
    using TensileLite::Client::sdmaRotateEngine;
    EXPECT_THROW(sdmaRotateEngine(3, 0, 14), std::runtime_error);
    EXPECT_THROW(sdmaRotateEngine(7, 0, 6), std::runtime_error);
    EXPECT_THROW(sdmaRotateEngine(0, 0, 14), std::runtime_error);
    EXPECT_THROW(sdmaRotateEngine(16, 0, 14), std::runtime_error);
    EXPECT_EQ(sdmaRotateEngine(6, 0, 6), 6u);
}

TEST(FusedA2ASdmaEngine_smoke, RotateReportsAnUnusableEngineFirst)
{
    using TensileLite::Client::sdmaRotateEngine;
    try
    {
        sdmaRotateEngine(3, -1, 6);
        FAIL();
    }
    catch(const std::runtime_error& e)
    {
        EXPECT_EQ(std::string(e.what()).find("14 xGMI"), std::string::npos);
    }
}

TEST(FusedA2ASdmaEngine_smoke, RotateRequiresFourteenXgmiEngines)
{
    using TensileLite::Client::sdmaRotateEngine;
    EXPECT_THROW(sdmaRotateEngine(2, -1, 6), std::runtime_error);
    EXPECT_THROW(sdmaRotateEngine(2, 1, 0), std::runtime_error);
    EXPECT_EQ(sdmaRotateEngine(2, 0, 6), 2u);
}

TEST(FusedA2ASdmaEngine_smoke, SpreadGivesEachRemotePeerItsOwnEngine)
{
    using TensileLite::Client::sdmaSpreadEngine;
    EXPECT_EQ(sdmaSpreadEngine(0xFFFF, 0), 1u);
    EXPECT_EQ(sdmaSpreadEngine(0xFFFF, 2), 3u);
    EXPECT_EQ(sdmaSpreadEngine(0xFFFF, 14), 15u);
    EXPECT_EQ(sdmaSpreadEngine(0xFFFF, 15), 1u);
    EXPECT_EQ(sdmaSpreadEngine(0b1011, 1), 3u);
}

TEST(FusedA2ASdmaEngine_smoke, SpreadKeepsASingleRecommendedEngine)
{
    using TensileLite::Client::sdmaSpreadEngine;
    EXPECT_EQ(sdmaSpreadEngine(1u << 6, 0), 6u);
    EXPECT_EQ(sdmaSpreadEngine(1u << 6, 3), 6u);
    EXPECT_EQ(sdmaSpreadEngine(1u, 1), 0u);
    EXPECT_EQ(sdmaSpreadEngine(0, 2), 0u);
}

TEST(FusedA2ASdmaEngine_smoke, RemoteQueuesRotateTheFirstRecommendedEngineOnGfx942AndGfx950)
{
    using TensileLite::Client::sdmaRemoteEngine;
    for(HSA_ENGINE_ID id : {gfx(9, 4, 2), gfx(9, 5, 0)})
    {
        EXPECT_EQ(sdmaRemoteEngine(id, (1u << 4) | (1u << 8), 14, 3, 0), 4u);
        EXPECT_EQ(sdmaRemoteEngine(id, 1u << 4, 14, 0, -1), 2u);
        EXPECT_EQ(sdmaRemoteEngine(id, 1u << 4, 14, 5, -1), 2u);
        EXPECT_THROW(sdmaRemoteEngine(id, 1u << 3, 14, 0, 0), std::runtime_error);
        EXPECT_THROW(sdmaRemoteEngine(id, 0, 14, 0, 0), std::runtime_error);
        EXPECT_THROW(sdmaRemoteEngine(id, 1u << 4, 6, 0, -1), std::runtime_error);
    }
}

TEST(FusedA2ASdmaEngine_smoke, RemoteQueuesSpreadOverTheRecommendedEnginesElsewhere)
{
    using TensileLite::Client::sdmaRemoteEngine;
    EXPECT_EQ(sdmaRemoteEngine(gfx(12, 5, 0), 0xFFFF, 0, 0, -1), 1u);
    EXPECT_EQ(sdmaRemoteEngine(gfx(12, 5, 0), 0xFFFF, 0, 2, -1), 3u);
    EXPECT_EQ(sdmaRemoteEngine(gfx(9, 0, 10), 1u << 3, 0, 1, 0), 3u);
}

class FusedA2AMultiProcess_multi_gpu
    : public ::testing::TestWithParam<std::tuple<Collective, uint32_t>>
{
};

class FusedA2ANonTransposedA_multi_gpu
    : public ::testing::TestWithParam<std::tuple<Collective, uint32_t>>
{
};

class FusedA2AStagingKeep_multi_gpu
    : public ::testing::TestWithParam<std::tuple<uint32_t, A2AGemmShape>>
{
};

// Four launches over two channels walk 0, 1, 0, 1, so each channel is reused
// once while every rank is a peer of the other.
void expect_ranks_pass(uint32_t                                          world,
                       std::vector<std::pair<std::string, std::string>> extraEnv,
                       uint32_t                                         launches = kLaunches)
{
    int deviceCount = 0;
    if(hipGetDeviceCount(&deviceCount) != hipSuccess || deviceCount < int(world))
        GTEST_SKIP() << "needs " << world << " devices, found " << deviceCount;

    uint16_t port = 0;
    ASSERT_TRUE(hipblaslt_bench::free_port(port)) << "could not reserve a loopback port";

    extraEnv.emplace_back("A2A_LAUNCHES", std::to_string(launches));

    std::vector<pid_t> pids(world, -1);
    for(uint32_t rank = 0; rank < world; ++rank)
    {
        const int spawned = hipblaslt_bench::spawn_rank(
            "--a2a-rank-child", rank, world, port, extraEnv, pids[rank]);
        if(spawned != 0)
        {
            pids[rank] = -1;
            hipblaslt_bench::kill_ranks(pids);
            FAIL() << "posix_spawn for rank " << rank << " -> errno " << spawned;
        }
    }

    std::vector<int> codes;
    if(!hipblaslt_bench::wait_for_ranks(pids, codes, kRankTimeoutSec))
    {
        hipblaslt_bench::kill_ranks(pids);
        FAIL() << "ranks did not finish within " << kRankTimeoutSec << "s";
    }

    for(uint32_t rank = 0; rank < world; ++rank)
        if(codes[rank] == hipblaslt_bench::kRankChildSkipped)
            GTEST_SKIP() << "rank " << rank << " reported the run as unsupported";

    for(uint32_t rank = 0; rank < world; ++rank)
        EXPECT_EQ(codes[rank], hipblaslt_bench::kRankChildPassed) << "rank " << rank;
}

TEST_P(FusedA2AMultiProcess_multi_gpu, ReusedChannelsStayCorrect)
{
    expect_ranks_pass(std::get<1>(GetParam()),
                      {{"A2A_COLLECTIVE", collective_name(std::get<0>(GetParam()))}});
}

TEST_P(FusedA2ANonTransposedA_multi_gpu, ReusedChannelsStayCorrect)
{
    expect_ranks_pass(std::get<1>(GetParam()),
                      {{"A2A_COLLECTIVE", collective_name(std::get<0>(GetParam()))},
                       {"A2A_TRANS_A", "N"}});
}

TEST_P(FusedA2AStagingKeep_multi_gpu, StagingBufferHoldsTheGatheredB)
{
    const A2AGemmShape shape = std::get<1>(GetParam());
    expect_ranks_pass(std::get<0>(GetParam()),
                      {{"A2A_COLLECTIVE", collective_name(Collective::A2AGemm)},
                       {"A2A_STAGING_KEEP", "1"},
                       {"A2A_TOKENS", std::to_string(shape.tokens)},
                       {"A2A_BLOCK_BOUND", std::to_string(shape.blockBound)}});
}

constexpr uint32_t kDeferredLaunches = 6;

struct DeferredCase
{
    const char* scenario;
    uint32_t    world;
};

class FusedA2ADeferred_multi_gpu : public ::testing::TestWithParam<DeferredCase>
{
};

class FusedA2ADeferredRecords_multi_gpu : public ::testing::TestWithParam<uint32_t>
{
};

class FusedA2ADeferredCapture_multi_gpu : public ::testing::TestWithParam<uint32_t>
{
};

TEST_P(FusedA2ADeferred_multi_gpu, MatchesInKernelAndLeavesFlagsZero)
{
    expect_ranks_pass(GetParam().world,
                      {{"A2A_DEFERRED_SCENARIO", GetParam().scenario}},
                      kDeferredLaunches);
}

TEST_P(FusedA2ADeferredRecords_multi_gpu, RejectsCallsWhileALaunchIsPending)
{
    expect_ranks_pass(GetParam(), {{"A2A_DEFERRED_SCENARIO", "records"}}, kDeferredLaunches);
}

TEST_P(FusedA2ADeferredCapture_multi_gpu, ReplaysTheCapturedLaunchAndWait)
{
    expect_ranks_pass(GetParam(), {{"A2A_DEFERRED_SCENARIO", "captured"}}, kDeferredLaunches);
}

TEST_P(FusedA2ADeferredCapture_multi_gpu, AnAbandonedCaptureFreesTheChannel)
{
    expect_ranks_pass(
        GetParam(), {{"A2A_DEFERRED_SCENARIO", "abandoned-capture"}}, kDeferredLaunches);
}

INSTANTIATE_TEST_SUITE_P(
    World,
    FusedA2ADeferred_multi_gpu,
    ::testing::ValuesIn([] {
        std::vector<DeferredCase> params;
        for(uint32_t world : kFusedWorlds)
            for(const char* scenario :
                {"immediate", "interleaved", "interleaved-reverse", "interleaved-shared-queues"})
                params.push_back({scenario, world});
        return params;
    }()),
    [](const ::testing::TestParamInfo<DeferredCase>& info) {
        std::string name = info.param.scenario;
        for(char& c : name)
            if(c == '-')
                c = '_';
        return name + "_" + std::to_string(info.param.world) + "gpu";
    });

const auto kDeferredWorldName = [](const ::testing::TestParamInfo<uint32_t>& info) {
    return std::to_string(info.param) + "gpu";
};

INSTANTIATE_TEST_SUITE_P(World,
                         FusedA2ADeferredRecords_multi_gpu,
                         ::testing::ValuesIn(kFusedWorlds),
                         kDeferredWorldName);

INSTANTIATE_TEST_SUITE_P(World,
                         FusedA2ADeferredCapture_multi_gpu,
                         ::testing::ValuesIn(kFusedWorlds),
                         kDeferredWorldName);

std::string collective_world_name(const ::testing::TestParamInfo<std::tuple<Collective, uint32_t>>& info)
{
    const Collective c   = std::get<0>(info.param);
    const char*      tag = c == Collective::GemmA2A   ? "GemmA2A"
                           : c == Collective::A2AGemm ? "A2AGemm"
                                                      : "Unknown";
    return std::string(tag) + "_" + std::to_string(std::get<1>(info.param)) + "gpu";
}

INSTANTIATE_TEST_SUITE_P(
    World,
    FusedA2AMultiProcess_multi_gpu,
    ::testing::Combine(::testing::ValuesIn(kFusedCollectives), ::testing::ValuesIn(kFusedWorlds)),
    collective_world_name);

INSTANTIATE_TEST_SUITE_P(
    World,
    FusedA2ANonTransposedA_multi_gpu,
    ::testing::Combine(::testing::ValuesIn(kFusedCollectives), ::testing::ValuesIn(kFusedWorlds)),
    collective_world_name);

INSTANTIATE_TEST_SUITE_P(
    World,
    FusedA2AStagingKeep_multi_gpu,
    ::testing::ValuesIn([] {
        std::vector<std::tuple<uint32_t, A2AGemmShape>> params;
        for(uint32_t world : kFusedWorlds)
            for(const A2AGemmShape& shape : kStagingKeepShapes)
                if(world <= shape.maxWorld)
                    params.emplace_back(world, shape);
        return params;
    }()),
    [](const ::testing::TestParamInfo<std::tuple<uint32_t, A2AGemmShape>>& info) {
        const A2AGemmShape shape = std::get<1>(info.param);
        return std::to_string(std::get<0>(info.param)) + "gpu_" + std::to_string(shape.tokens)
               + "x" + std::to_string(shape.blockBound);
    });
