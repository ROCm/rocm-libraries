// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "a2a_bench.hpp"
#include "flops.hpp"
#include "program_options.hpp"

#include <functional>
#include <string>

using namespace hipblaslt_bench;
using namespace roc; // For emulated program_options

int main(int argc, char* argv[])
try
{
    const hipblaslt_bench::LauncherEnv env = hipblaslt_bench::read_launcher_env();

    Arguments arg;
    arg.init();

    bool verify     = false;
    bool timing     = false;
    bool numaBind   = false;
    bool stagingKeep = false;
    // 0 marks "not given on the command line".
    int         a2a_world  = 0;
    int         sdmaRotate = kSdmaRotateDefault;
    std::string a2a_mode;
    std::string a2a_completion;

    options_description desc("hipblaslt-bench-a2a command line options");
    desc.add_options()
        // clang-format off
        ("sizem,m",
         value<int64_t>(&arg.M[0])->default_value(18432),
         "Feature extent (free0); a2a-gemm defaults to 8192")

        ("sizen,n",
         value<int64_t>(&arg.N[0])->default_value(2048),
         "Token extent (free1)")

        ("sizek,k",
         value<int64_t>(&arg.K[0])->default_value(8192),
         "Bound extent")

        ("transA",
         value<char>(&arg.transA)->default_value('T'),
         "N = no transpose, T = transpose")

        ("a2a_mode",
         value<std::string>(&a2a_mode)->default_value(kCollectiveGemmA2A),
         "gemm-a2a: all-to-all of D's leading features after the GEMM;"
         " a2a-gemm: all-to-all of B before the GEMM")

        ("a2a_completion",
         value<std::string>(&a2a_completion)->default_value("in-kernel"),
         "in-kernel: the matmul retires with this rank's receive buffer full;"
         " deferred: gemm-a2a only, each matmul is followed by hipblasLtExperimentalDeviceCommWait")

        ("a2a_extent",
         value<int64_t>(&arg.a2a_extent)->default_value(10240),
         "Features taking the all-to-all path; a2a-gemm uses K")

        ("a2a_world",
         value<int>(&a2a_world)->default_value(0),
         "Checked against WORLD_SIZE, which wins")

        ("a2a_staging_keep",
         value<bool>(&stagingKeep)->default_value(false),
         "a2a-gemm: also leave every rank's block in the staging buffer")

        ("timing",
         value<bool>(&timing)->default_value(false),
         "Measure latency; otherwise only the configuration is reported")

        ("iters,i",
         value<int32_t>(&arg.iters)->default_value(10),
         "Enqueues per sample; also sizes the --verify pass")

        ("cold_iters,j",
         value<int32_t>(&arg.cold_iters)->default_value(2),
         "Cold iterations to run before entering the timing loop")

        ("adaptive",
         value<bool>(&arg.adaptive)->default_value(false),
         "Self-size the sample count; runs no --cold_iters warmup")

        ("fused-a2a-sdma-rotate",
         value<int>(&sdmaRotate)->default_value(kSdmaRotateDefault),
         "gfx942 and gfx950: move each remote peer SDMA queue this many steps along the even"
         " xGMI engines 2,4,...,14 from its KFD recommendation; nonzero requires 14 xGMI SDMA"
         " engines. Ignored on other architectures, which spread the remote peer queues over"
         " the recommended engines")

        ("numa-bind",
         value<bool>(&numaBind)->default_value(false),
         "Prefer the device's NUMA node for this process's memory (MPOL_PREFERRED)")

        ("verify,v",
         value<bool>(&verify)->default_value(false),
         "Check every launch of a pass run before the timed one")

        ("help,h", "produces this help message");
    // clang-format on

    variables_map vm;
    store(parse_command_line(argc, argv, desc), vm);
    notify(vm);

    if(vm.count("help"))
    {
        hipblaslt_cout << desc << "\n"
                       << "Rank identity comes from RANK / WORLD_SIZE / LOCAL_RANK / MASTER_ADDR"
                          " / MASTER_PORT. With none set the run is single-rank.\n";
        return 0;
    }

    const Collective collective = parse_collective(a2a_mode.c_str());
    if(collective == Collective::Unknown)
    {
        hipblaslt_cerr << "error: unknown --a2a_mode " << a2a_mode << "\n";
        return 1;
    }
    if(arg.transA != 'N' && arg.transA != 'T')
    {
        hipblaslt_cerr << "error: --transA " << arg.transA << " is not N or T\n";
        return 1;
    }
    if(collective == Collective::A2AGemm)
    {
        if(vm["sizem"].defaulted())
            arg.M[0] = 8192;
        if(!vm["a2a_extent"].defaulted() && arg.a2a_extent != arg.K[0])
        {
            hipblaslt_cerr << "error: a2a-gemm gathers all of K; --a2a_extent " << arg.a2a_extent
                           << " is not K " << arg.K[0] << "\n";
            return 1;
        }
        arg.a2a_extent = arg.K[0];
    }

    hipblasLtExperimentalA2ACompletionMode_t completion
        = HIPBLASLT_EXPERIMENTAL_A2A_COMPLETION_IN_KERNEL_FULL;
    if(a2a_completion == "deferred")
        completion = HIPBLASLT_EXPERIMENTAL_A2A_COMPLETION_DEFERRED;
    else if(a2a_completion != "in-kernel")
    {
        hipblaslt_cerr << "error: unknown --a2a_completion " << a2a_completion << "\n";
        return 1;
    }
    if(completion == HIPBLASLT_EXPERIMENTAL_A2A_COMPLETION_DEFERRED
       && collective != Collective::GemmA2A)
    {
        hipblaslt_cerr << "error: --a2a_completion deferred supports only --a2a_mode gemm-a2a\n";
        return 1;
    }

    arg.timing = timing ? 1 : 0;
    if(verify)
        arg.norm_check = arg.allclose_check = 1;

    if(a2a_world != 0 && a2a_world != int(env.world))
    {
        hipblaslt_cerr << "error: --a2a_world " << a2a_world << " disagrees with WORLD_SIZE "
                       << env.world << "\n";
        return 1;
    }
    arg.a2a_world = uint8_t(env.world);

    if(numaBind && !prefer_device_numa_node(env.local_rank))
        return 1;

    hipblaslt_bench::TcpRendezvous rendezvous(env, kRendezvousTimeoutSec);
    if(!join_group(env, rendezvous, HIPBLASLT_EXPERIMENTAL_DEVICE_COMM_MAX_WORLD))
        return 0;

    const auto agreement = make_agreement(rendezvous, env.world);

    RankResources res;
    res.rendezvous = &rendezvous;
    res.collective = collective;
    res.completion  = completion;
    res.stagingKeep = stagingKeep;
    if(!setup_rank(env, arg, res, sdmaRotate))
        return 1;

    hipblasLtMatmulHeuristicResult_t heur{};
    int                              algoCount  = 0;
    const hipblasStatus_t            algoStatus = select_algo(res, heur, algoCount);
    if(algoStatus != HIPBLAS_STATUS_SUCCESS)
    {
        hipblaslt_cerr << "error: hipblasLtMatmulAlgoGetHeuristic -> " << int(algoStatus) << "\n";
        return 1;
    }
    if(!agreement.agree(algoCount > 0, std::logical_and<>{}))
    {
        hipblaslt_cout << "skipped: no fused GEMM+A2A solution in the loaded library\n";
        return 0;
    }

    uint32_t                       launchCount = 0;
    hipblasStatus_t                lastStatus  = HIPBLAS_STATUS_SUCCESS;
    std::vector<hipblasLtBfloat16> hostGold, hostLanded;

    auto launch = [&](int64_t launchIndex) {
        make_launch(res, heur, launchCount, lastStatus, float(arg.beta))(launchIndex);
        if(lastStatus != HIPBLAS_STATUS_SUCCESS)
        {
            hipblaslt_cerr << "error: rank " << env.rank << ": launch -> " << int(lastStatus)
                           << std::endl;
            hipblaslt_abort();
        }
    };
    auto check = [&](int64_t launchIndex) {
        return collective == Collective::A2AGemm
                    ? a2a_gemm_check(env, arg, res, launchIndex)
                    : gemm_a2a_check(env, arg, res, 0, hostGold, hostLanded);
    };
    auto writeInput = [&](int64_t launchIndex) {
        return collective != Collective::A2AGemm
               || agreement.agree(a2a_gemm_write_input(env, arg, res, launchIndex),
                                  std::logical_and<>{});
    };

    if(arg.timing)
    {
        hipblaslt_bench::TimingConfig cfg;
        cfg.adaptive      = arg.adaptive;
        cfg.iters         = arg.iters;
        cfg.use_gpu_timer = false;
        if(arg.adaptive)
        {
            cfg.warmup_time         = arg.warmup_time;
            cfg.sample_time         = arg.sample_time;
            cfg.measure_time        = arg.measure_time;
            cfg.max_measure_time    = arg.max_measure_time;
            cfg.min_iters           = arg.min_iters;
            cfg.max_iters           = arg.max_iters;
            cfg.noise_threshold     = arg.noise_threshold;
            cfg.stability_threshold = arg.stability_threshold;
            cfg.stability_window    = arg.stability_window;
            cfg.stability_interval  = arg.stability_interval;
        }

        bool verified = true;
        if(arg.norm_check || arg.allclose_check)
        {
            for(int32_t i = 0; i < arg.iters; ++i)
            {
                if(!writeInput(i))
                    return 1;
                launch(0);
                if(hipStreamSynchronize(res.stream) != hipSuccess || !check(i))
                    verified = false;
            }
            if(!agreement.agree(fill_hpl(env, arg, res), std::logical_and<>{}))
                return 1;
        }

        if(!agreement.agree(verified, std::logical_and<>{}))
        {
            hipblaslt_cerr << "error: verification failed\n";
            return 1;
        }

        if(!arg.adaptive)
            for(int32_t i = 0; i < arg.cold_iters; ++i)
                launch(0);

        hipblaslt_bench::TimingResult result;
        if(cfg.adaptive)
            if(const auto err = hipblaslt_bench::validate_adaptive_config(cfg); !err.empty())
                hipblaslt_cerr << "hipblaslt adaptive timing: invalid config: " << err << "\n";
        const bool measured = hipblaslt_bench::run_measurement<ClientBenchmarkHooks>(
            launch, cfg, nullptr, nullptr, res.stream, result, {}, agreement);

        if(!agreement.agree(measured, std::logical_and<>{}))
        {
            if(measured)
                hipblaslt_cerr << "error: peer rank failed\n";
            else
                hipblaslt_cerr << "error: the matmul could not be timed\n";
            return 1;
        }

        const double slowest = agreement.agree(result.median_us, MaxOp{});
        if(env.rank == 0)
        {
            const double gflops = gemm_gflop_count<hipblasLtBfloat16>(arg.M[0], arg.N[0], arg.K[0]);

            hipblaslt_cout << "a2a_mode,a2a_world,a2a_extent,M,N,K,hipblaslt-Gflops,us\n"
                           << collective_name(collective) << "," << unsigned(arg.a2a_world) << ","
                           << arg.a2a_extent << "," << arg.M[0] << "," << arg.N[0] << ","
                           << arg.K[0] << ","
                           << hipblaslt_bench::rate_per_second(gflops, slowest, -1.0) << ","
                           << slowest << "\n";
        }
    }
    else
    {
        if(env.rank == 0)
            hipblaslt_cout << "a2a_mode,a2a_world,a2a_extent,M,N,K\n"
                           << collective_name(collective) << "," << unsigned(arg.a2a_world) << ","
                           << arg.a2a_extent << "," << arg.M[0] << "," << arg.N[0] << ","
                           << arg.K[0] << "\n";

        launch(0);
        bool ok = hipStreamSynchronize(res.stream) == hipSuccess;
        if(ok && (arg.norm_check || arg.allclose_check) && !check(0))
            ok = false;

        if(!agreement.agree(ok, std::logical_and<>{}))
        {
            if(ok)
                hipblaslt_cerr << "error: peer rank failed\n";
            else
                hipblaslt_cerr << "error: verification failed\n";
            return 1;
        }
    }
    return 0;
}
catch(const std::exception& e)
{
    hipblaslt_cerr << "error: " << e.what() << "\n";
    return 1;
}
