/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2022-2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 *******************************************************************************/

#include <Tensile/Contractions.hpp>
#include <Tensile/DataTypes.hpp>
#include <Tensile/EmbeddedLibrary.hpp>
#include <Tensile/FusedA2A.hpp>
#include <Tensile/MasterSolutionLibrary.hpp>
#include <Tensile/Tensile.hpp>
#include <Tensile/hip/HipHardware.hpp>
#include <Tensile/hip/HipSolutionAdapter.hpp>
#include <Tensile/hip/HipUtils.hpp>

#include "BenchmarkTimer.hpp"
#include "ClientConfig.hpp"
#include "ClientProblemFactory.hpp"
#include "DataInitialization.hpp"
#include "DeviceContext.hpp"
#include "HardwareMonitorListener.hpp"
#include "MetaRunListener.hpp"
#include "ProgressListener.hpp"
#include "ReferenceValidator.hpp"
#include "SplitPlacement.hpp"
#include "SolutionIterator.hpp"
#include "SynchronizerValidator.hpp"
#include "TimingEvents.hpp"
#include "TimingInstrumentation.hpp"

#include "LibraryUpdateReporter.hpp"
#include "LogReporter.hpp"
#include "MetaResultReporter.hpp"
#include "PerformanceReporter.hpp"
#include "ResultFileReporter.hpp"
#include "ResultReporter.hpp"

#include "ProgramOptions.hpp"
#include "Utility.hpp"
#include "TensileLiteClientVersion.hpp"

#if TENSILELITE_CLIENT_ENABLE_ROCPROFSDK
#include "Profiler.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#if defined(__linux__)
// Used by getMinKernelSizeToGwEnd() to parse .co ELF symbol tables. <elf.h>
// is glibc-only, so the whole ELF code path is Linux-gated.
#include <cstring> // std::memcmp / std::strcmp
#include <elf.h>
#include <limits> // std::numeric_limits<> sentinel
#endif
#if defined(__linux__)
#include <cerrno>
#include <linux/mempolicy.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <sstream>
#include <string_view>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace TensileLite
{
    namespace Client
    {
        __global__ void flush_icache()
        {
            asm __volatile__("s_icache_inv \n\t"
                             "s_nop 0 \n\t"
                             "s_nop 0 \n\t"
                             "s_nop 0 \n\t"
                             "s_nop 0 \n\t"
                             "s_nop 0 \n\t"
                             "s_nop 0 \n\t"
                             "s_nop 0 \n\t"
                             "s_nop 0 \n\t"
                             "s_nop 0 \n\t"
                             "s_nop 0 \n\t"
                             "s_nop 0 \n\t"
                             "s_nop 0 \n\t"
                             "s_nop 0 \n\t"
                             "s_nop 0 \n\t"
                             "s_nop 0 \n\t"
                             "s_nop 0 \n\t" ::
                                 :);
        }

        uint32_t flush_grid_size()
        {
            hipDeviceProp_t deviceProps;
            HIP_CHECK_EXC(hipGetDeviceProperties(&deviceProps, 0));
            uint32_t numBlocks = deviceProps.multiProcessorCount * 60;
            return numBlocks;
        }

        float estimate_flush_kernel_time(hipStream_t stream, bool useGPUTimer)
        {
            const int                                                   flushIter = 100000;
            hipEvent_t                                                  start, stop;
            std::chrono::time_point<std::chrono::high_resolution_clock> begTime;

            if(useGPUTimer)
            {
                HIP_CHECK_EXC(hipEventCreate(&start));
                HIP_CHECK_EXC(hipEventCreate(&stop));
            }

            //warmup runs
            for(int i = 0; i < flushIter; i++)
            {
                hipLaunchKernelGGL(flush_icache, flush_grid_size(), 64, 0, stream);
            }

            if(useGPUTimer)
            {
                HIP_CHECK_EXC(hipEventRecord(start, stream));
            }
            else
            {
                HIP_CHECK_EXC(hipStreamSynchronize(stream));
                begTime = std::chrono::high_resolution_clock::now();
            }

            for(int i = 0; i < flushIter; i++)
            {
                hipLaunchKernelGGL(flush_icache, flush_grid_size(), 64, 0, stream);
            }

            float time{};

            if(useGPUTimer)
            {
                HIP_CHECK_EXC(hipEventRecord(stop, stream));
                HIP_CHECK_EXC(hipEventSynchronize(stop));
            }

            HIP_CHECK_EXC(hipStreamSynchronize(stream));

            if(useGPUTimer)
            {
                HIP_CHECK_EXC(hipEventElapsedTime(&time, start, stop));
                HIP_CHECK_EXC(hipEventDestroy(start));
                HIP_CHECK_EXC(hipEventDestroy(stop));
            }
            else
            {
                time = std::chrono::duration<float,
                                             std::milli>{std::chrono::high_resolution_clock::now()
                                                         - begTime}
                           .count();
            }
            return time / flushIter;
        }

        template <typename T>
        po::typed_value<T>* value_default(std::string const& desc)
        {
            return po::value<T>()->default_value(T(), desc);
        }

        template <typename T>
        po::typed_value<T>* value_default()
        {
            return po::value<T>()->default_value(T());
        }

        template <typename T>
        po::typed_value<std::vector<T>>* vector_default_empty()
        {
            return value_default<std::vector<T>>("[]");
        }

        po::options_description all_options()
        {
            po::options_description options("Tensile client options");

            // clang-format off
            options.add_options()
                ("help,h", "Show help message.")

                ("config-file",              vector_default_empty<std::string>(), "INI config file(s) to read.")

                ("library-file,l",           po::value<std::string>(), "Load a (YAML) solution library.  If not specified, we will use "
                                                                       "the embedded library, if available.")
                ("code-object,c",            vector_default_empty<std::string>(), "Code object file with kernel(s).  If none are "
                                                                                  "specified, we will use the embedded code "
                                                                                  "object(s) if available.")

                ("performance-metric",       po::value<PerformanceMetric>()->default_value(PerformanceMetric::DeviceEfficiency), "Metric for benchmarking results")

                ("problem-identifier",       po::value<std::string>(), "Problem identifier (Einstein notation). Required.")

                ("type",                     po::value<rocisa::DataType>()->default_value(rocisa::DataType::None), "Data type")
                ("a-type",                   po::value<rocisa::DataType>()->default_value(rocisa::DataType::None), "A data type")
                ("b-type",                   po::value<rocisa::DataType>()->default_value(rocisa::DataType::None), "B data type")
                ("c-type",                   po::value<rocisa::DataType>()->default_value(rocisa::DataType::None), "C data type")
                ("d-type",                   po::value<rocisa::DataType>()->default_value(rocisa::DataType::None), "D data type")
                ("e-type",                   po::value<rocisa::DataType>()->default_value(rocisa::DataType::None), "E data type")
                ("amaxD-type",               po::value<rocisa::DataType>()->default_value(rocisa::DataType::None), "amaxD data type")
                ("alpha-type",               po::value<rocisa::DataType>()->default_value(rocisa::DataType::None), "alpha data type")
                ("beta-type",                po::value<rocisa::DataType>()->default_value(rocisa::DataType::None), "beta data type")
                ("compute-input-type-A",     po::value<rocisa::DataType>()->default_value(rocisa::DataType::None), "compute input data type A")
                ("compute-input-type-B",     po::value<rocisa::DataType>()->default_value(rocisa::DataType::None), "compute input data type B")
                ("f32-xdl-math-op",          po::value<rocisa::DataType>()->default_value(rocisa::DataType::None), "Use xf32 compute for float input and output matrices.")
                ("mx-a-block",               po::value<int>()->default_value(0), "block of mx datatype input matrix A")
                ("mx-b-block",               po::value<int>()->default_value(0), "block of mx datatype input matrix B")
                ("mx-a-free-block",          po::value<int>()->default_value(1), "free-dimension (M) extent of one mx scaling tile for matrix A; 1 = one scale per row")
                ("mx-b-free-block",          po::value<int>()->default_value(1), "free-dimension (N) extent of one mx scaling tile for matrix B; 1 = one scale per column")
                ("mx-a-type",                po::value<rocisa::DataType>()->default_value(rocisa::DataType::E8), "type of mx datatype input matrix A")
                ("mx-b-type",                po::value<rocisa::DataType>()->default_value(rocisa::DataType::E8), "type of mx datatype input matrix B")
                ("swizzle-tensor-a",         po::value<bool>()->default_value(false), "Swizzle input tensor A.")
                ("swizzle-tensor-b",         po::value<bool>()->default_value(false), "Swizzle input tensor B.")
                ("fused-a2a",                po::value<FusedA2A>()->default_value(FusedA2A::Disabled), "Fused A2A mode: Disabled, GemmA2A (all-to-all PUSH from the GEMM epilogue), A2AGemm (B's K shards gathered from the peers into a2aBuf one shard at a time) or GemmRS (reduce-scatter of D along N: each rank's token segment gets every rank's partial D).")
                ("split-devices",          po::value<int>()->default_value(1), "Split each problem across N consecutive devices (device-idx .. device-idx+N-1), one stream each, and run the slices concurrently. Devices 0..N-2 get size/N, the last device gets the rest; that share is rounded up so each device's D slice starts on a multiple of 256 bytes when the last device then has at most 1% less work, else it is not rounded and a hint says how to pad. --split-dim M: A is split, B replicated. --split-dim N: B is split, A replicated. Each device writes its slice into its own full-size D at the slice's final offset (nothing goes to a peer); the slices are read back and validated after the timed run. Reported time is the slowest device; reported GFlops are for the full problem. Needs the all-solutions run (no --best-solution). For partitioned GPUs (e.g. NPS2: N=2). 1 = off.")
                ("split-dim",              po::value<std::string>()->default_value("M"), "Dimension --split-devices splits: M or N.")
                ("split-align",            po::value<std::string>()->default_value("auto"), "With --split-devices, how the share of the split dimension is rounded so each device's slice of the split operand, C and D starts on a multiple of 256 bytes, the same rule as hipBLASLt PartitionedGemm: auto = round up when the balance changes by at most 1%; off = always size/N (to measure the misaligned case); force = always round up, as long as the last device keeps work.")
                ("split-placement",        po::value<std::string>()->default_value("RRRR"), "With --split-devices, one letter each for A, B, C, D: R = a copy on every device, S = one copy that the other devices access over peer access. Only the operand the split does not cut (B for --split-dim M, A for --split-dim N) and D can be shared; a shared operand is the copy of the last device, and the other devices validate against its data. A shared D is the one of device-idx, and every device writes its slice into it.")
                ("split-free-run",         po::value<bool>()->default_value(false), "With --split-devices, do not join the devices after every launch. By default each launch ends with a join (every device's stream writes a counter after its slice and waits for the other devices' counters), so a launch starts only when the one before it has finished on every device, as successive launches of one kernel on one stream do; that is the time to compare with an unsplit run. With this option the devices run their launches back to back, each at its own pace, and are only waited for at the end of a group of enqueues. Nothing is written after a launch that stores into another device's memory (a shared D, or the peer D of an OutputPeerD kernel), whereas hipBLASLt's PartitionedGemm::run() writes a word after such a launch, so free-run times with a shared D come out slightly lower than PartitionedGemm's and are not directly comparable with them.")
                ("mx-scale-format",          po::value<int>()->default_value(0), "MX scale data format (0=none, 1=pre-swizzle for GPU kernel layout)")
                ("activation-compute-type",  po::value<rocisa::DataType>()->default_value(rocisa::DataType::None), "Activation compute type.")
                ("high-precision-accumulate", po::value<bool>()->default_value(false), "Use high-precision accumulate.")
                ("sparse",                   po::value<int>()->default_value(0), "A or B matrix is sparse matrix.")
                ("strided-batched",          po::value<bool>()->default_value(true), "Use strided-batched or general batched")
                ("batch-mode",               po::value<int>()->default_value(0), "Runtime batch ABI: 0=strided, 1=pointer array")
                ("grouped-gemm",             po::value<bool>()->default_value(false), "Use grouped gemm")
                ("kernel-language",          po::value<KernelLanguage>()->default_value(KernelLanguage::Any), "Select kernel language.")
                ("deterministic-mode",       po::value<bool>()->default_value(false), "Enforce deterministic summation patterns"
                                                                                      "by not splitting U among workgroups")

                ("init-seed",                po::value<unsigned int>()->default_value(0), "The seed for srand")
                ("init-a",                   po::value<InitMode>()->default_value(InitMode::Random), "Initialization for A")
                ("init-b",                   po::value<InitMode>()->default_value(InitMode::Random), "Initialization for B")
                ("init-c",                   po::value<InitMode>()->default_value(InitMode::Random), "Initialization for C")
                ("init-d",                   po::value<InitMode>()->default_value(InitMode::Zero), "Initialization for D")
                ("init-e",                   po::value<InitMode>()->default_value(InitMode::Zero), "Initialization for E")
                ("init-gate",                po::value<InitMode>()->default_value(InitMode::Random),  "Initialization for gate residual")
                ("init-alpha",               po::value<InitMode>()->default_value(InitMode::Two), "Initialization for alpha")
                ("init-beta",                po::value<InitMode>()->default_value(InitMode::Two), "Initialization for beta")
                ("init-bias",                po::value<InitMode>()->default_value(InitMode::One), "Initialization for bias")
                ("init-scaleA",              po::value<InitMode>(), "Initialization for scaleA (default Two, or Maf1_0 when init-a is Maf1_0)")
                ("init-scaleB",              po::value<InitMode>(), "Initialization for scaleB (default Two, or Maf1_0 when init-b is Maf1_0)")
                ("init-scaleC",              po::value<InitMode>()->default_value(InitMode::Two), "Initialization for scaleC")
                ("init-scaleD",              po::value<InitMode>()->default_value(InitMode::Two), "Initialization for scaleD")
                ("init-scaleAlphaVec",       po::value<InitMode>()->default_value(InitMode::One), "Initialization for scaleAlphaVec")
                ("init-mx-a",                po::value<InitMode>(), "Initialization for MX Scale for A (default One, or the init-a mode when init-a is Maf1_0, Maf2_0 or Maf2_0UnitScale)")
                ("init-mx-b",                po::value<InitMode>(), "Initialization for MX Scale for B (default One, or the init-b mode when init-b is Maf1_0, Maf2_0 or Maf2_0UnitScale)")
                ("mx-data-generator",        po::value<int>()->default_value(-1), "A/B data source. -1: mxDataGenerator for MX inputs only. 1: mxDataGenerator for A/B, MX or not (non-MX A/B must be FP8/BF8; a non-MX side with a Maf* init keeps that init). 0: init-a/init-b like non-MX inputs, MX or not, with MX scales from init-mx-a/init-mx-b (MX FP8/BF8/FP4 data).")
                ("pristine-on-gpu",          po::value<bool>()->default_value(true), "Keep a pristine copy of inputs on GPU for performance")
                ("c-equal-d",                po::value<bool>()->default_value(false), "C equals D")
                ("print-valids",             po::value<bool>()->default_value(false), "Print values that pass validation")
                ("verify-reference-reuse",   po::value<bool>()->default_value(false), "Recompute the CPU reference even when its inputs are unchanged and fail if the result differs (also: TENSILELITE_VERIFY_REFERENCE_REUSE=1)")
                ("verify-upload-skip",       po::value<bool>()->default_value(false), "Read back every GPU input upload skipped because the GPU copy is current and fail if it differs from the host data, and every skipped batched-pointer array upload and fail if it differs from the recomputed pointers (also: TENSILELITE_VERIFY_UPLOAD_SKIP=1)")
                ("print-max",                po::value<int>()->default_value(-1), "Max number of values to print")
                ("num-elements-to-validate", po::value<int>()->default_value(0), "Number of elements to validate")
                ("rounding-bias-check",      po::value<bool>()->default_value(false),
                "Diagnostic: count how many elements of D lie above and below the reference, split by the"
                " reference's sign, to flag one-sided (directed) rounding that the tolerance check passes."
                " Information only, never fails validation: adds rounding-bias* columns (verdict, sign and"
                " magnitude z-scores, mean error in ULPs of D's type, below/above counts) to the log"
                " output's result row (not to --results-file); the full breakdown is logged at log-level"
                " Debug. Real D types only (complex D reads N/A). Needs num-elements-to-validate != 0.")
                ("rounding-bias-threshold",  po::value<double>()->default_value(5.0),
                "|z| above which rounding-bias-check calls the error one-sided.")
                ("check-synchronizer",       po::value<bool>()->default_value(true),
                "Fail the run if a StreamK, GSU MBSK or output-amax kernel leaves the shared Synchronizer buffer nonzero on exit."
                " Solutions known not to use the buffer are skipped.")
                ("validate-after-enqueues",  po::value<bool>()->default_value(false),
                "Validate final output and synchronizer state after each enqueue group; requires c-equal-d=false.")
                ("bounds-check",             po::value<BoundsCheckMode>()->default_value(BoundsCheckMode::Disable),
                "1:Use sentinel values to check memory boundaries."
                "2:Memory bound check by front guard page"
                "3:Memory bound check by back guard page"
                "4:Memory bound check by both side guard page")
                ("prune-mode",               po::value<PruneSparseMode>()->default_value(PruneSparseMode::PruneRandom), "prune Sparse mode")

                ("print-tensor-a",                  po::value<bool>()->default_value(false), "Print tensor A.")
                ("print-tensor-b",                  po::value<bool>()->default_value(false), "Print tensor B.")
                ("print-tensor-c",                  po::value<bool>()->default_value(false), "Print tensor C.")
                ("print-tensor-d",                  po::value<bool>()->default_value(false), "Print tensor D.")
                ("print-tensor-ref",                po::value<bool>()->default_value(false), "Print reference tensor D.")
                ("print-tensor-bias",               po::value<bool>()->default_value(false), "Print tensor Bias.")
                ("print-tensor-gate",               po::value<bool>()->default_value(false), "Print tensor GateResidual.")
                ("print-tensor-scale-alpha-vec",    po::value<bool>()->default_value(false), "Print tensor ScaleAlphaVec.")
                ("print-tensor-amaxd",              po::value<bool>()->default_value(false), "Print tensor AmaxD value from both CPU and GPU.")

                ("dump-tensors",             po::value<bool>()->default_value(false), "Binary dump tensors instead of printing.")

                ("device-idx",               po::value<int>()->default_value(0), "Device index")
                ("world",                    po::value<std::vector<int>>()->default_value(std::vector<int>()), "Fused GEMM+A2A: device count of each problem, one value per problem-size.")
                ("fused-a2a-extent",         po::value<std::vector<int>>()->default_value(std::vector<int>()), "Fused GEMM+A2A: extent that goes all-to-all, one value per problem-size: leading feature (M) count for GemmA2A, reduction (K) count for A2AGemm (defaults to K), M for GemmRS (defaults to M).")
                ("world-filter",             po::value<std::vector<int>>()->default_value(std::vector<int>()), "Fused GEMM+A2A: run only the problems whose world is listed; empty runs all.")
                ("a2a-staging-keep",         po::value<bool>()->default_value(false), "A2AGemm: a2aBuf also receives this rank's own block and ends up holding the whole gathered B, which is validated.")
                ("fused-a2a-drain-recv",     po::value<int>()->default_value(1), "Runtime drainRecv flag passed to the fused kernel (1=on): the kernel exits only once this card's recv buffer is complete.")
                ("fused-a2a-drain-send",     po::value<int>()->default_value(1), "Runtime drainSend flag passed to the fused kernel (1=on): the kernel exits only once this card's engines have finished reading D[0:AM), so D can be reused on stream order alone. Independent of --fused-a2a-drain-recv.")
                ("fused-a2a-sdma-rotate",    po::value<int>(), "Fused A2A, gfx942 and gfx950: move each remote peer SDMA queue this many steps along the even xGMI engines 2,4,...,14 from its KFD recommendation; nonzero requires 14 xGMI SDMA engines; the loopback queue uses engine 0. Ignored on other architectures, which spread the remote peer queues over the engines of the recommended mask, engine 0 included; a gfx1250 rank with more remote ranks than those engines opens no queue to the ranks on its own card. Defaults to -1.")
                ("numa-bind",                po::value<int>(), "nonzero: the process allocates with MPOL_LOCAL (memory stays on the node it is first touched from, out of automatic NUMA balancing); 0: system default policy. Defaults to 1 with --fused-a2a, else 0.")
                ("use-default-stream",       po::value<bool>()->default_value(false), "Use default Hip stream to run kernels.")

                ("num-warmups",              po::value<int>()->default_value(0), "Number of warmups to run")
                ("sync-after-warmups",       po::value<bool>()->default_value(true), "Synchronize GPU after warmup kernel runs (ignored when nothing is timed)")
                ("num-benchmarks",           po::value<int>()->default_value(1), "Number of benchmarks to run")
                ("num-enqueues-per-sync",    po::value<int>()->default_value(1), "Enqueues per sync, will affect by min-flops-per-sync")
                ("max-enqueues-per-sync",    po::value<int>()->default_value(-1), "Max Enqueues per sync, will affect by min-flops-per-sync")
                ("num-syncs-per-benchmark",  po::value<int>()->default_value(1), "Syncs per benchmark")
                ("skip-slow-solution-ratio", po::value<float>()->default_value(0.0), "ratio to skip slow solution during warm-up stage")
                ("min-flops-per-sync",       po::value<size_t>()->default_value(0), "Minimum number of flops per sync to increase stability for small problems.")
                ("use-gpu-timer",            po::value<bool>()->default_value(true), "Use GPU timer")
                ("sleep-percent",            po::value<int>()->default_value(0), "Sleep percentage")
                ("hardware-monitor",         po::value<bool>()->default_value(true), "Use hardware monitor.")

                ("perf-l2-read-hits",        po::value<double>()->default_value(0.0), "L2 read hits")
                ("perf-l2-write-hits",       po::value<double>()->default_value(0.5), "L2 write hits")
                ("perf-l2-read-bw-mul",      po::value<double>()->default_value(2.0), "L2 read bandwidth multiplier")
                ("perf-read-efficiency",     po::value<double>()->default_value(0.85), "Read efficiency")
                ("csv-export-extra-cols",    po::value<bool>()->default_value(false), "CSV exports winner information")
                ("csv-merge-same-problems",  po::value<bool>()->default_value(false), "CSV merge rows of same problem id")
                ("PrintWinnersOnly",         po::value<bool>()->default_value(false), "PrintWinnersOnly")
                ("print-rejected-predicates", po::value<bool>()->default_value(false), "Log the evaluation of every predicate of "
                                                                                       "solutions rejected by their predicates (needs "
                                                                                       "log-level Verbose or Debug).")

                ("problem-size,p",           vector_default_empty<std::string>(), "Specify a problem size.  Comma-separated list of "
                                                                                  "sizes, in the order of the Einstein notation.")

                ("prob-sol-map",             vector_default_empty<std::string>(), "[probIdx, solIdx]")

                ("a-strides",                vector_default_empty<std::string>(), "Unspecified means default stride "
                                                                                  "(prev_dim_stride*prev_dim_size)"
                                                                                  "specifying once applies to all problem sizes, "
                                                                                  "otherwise specify once per problem size.")

                ("b-strides",                vector_default_empty<std::string>(), "Unspecified means default stride "
                                                                                  "(prev_dim_stride*prev_dim_size)"
                                                                                  "specifying once applies to all problem sizes, "
                                                                                  "otherwise specify once per problem size.")

                ("c-strides",                vector_default_empty<std::string>(), "Unspecified means default stride "
                                                                                  "(prev_dim_stride*prev_dim_size)"
                                                                                  "specifying once applies to all problem sizes, "
                                                                                  "otherwise specify once per problem size.")

                ("d-strides",                vector_default_empty<std::string>(), "Unspecified means default stride "
                                                                                  "(prev_dim_stride*prev_dim_size)"
                                                                                  "specifying once applies to all problem sizes, "
                                                                                  "otherwise specify once per problem size.")

                ("e-strides",                vector_default_empty<std::string>(), "Unspecified means default stride "
                                                                                  "(prev_dim_stride*prev_dim_size)"
                                                                                  "specifying once applies to all problem sizes, "
                                                                                  "otherwise specify once per problem size.")
                ("bias-strides",             vector_default_empty<std::string>(), "Unspecified means default stride "
                                                                                  "(prev_dim_stride*prev_dim_size)"
                                                                                  "specifying once applies to all problem sizes, "
                                                                                  "otherwise specify once per problem size.")
                ("gate-strides",             vector_default_empty<std::string>(), "Unspecified means default stride "
                                                                                  "(prev_dim_stride*prev_dim_size)"
                                                                                  "specifying once applies to all problem sizes, "
                                                                                  "otherwise specify once per problem size.")
                ("problem-start-idx",        po::value<int>()->default_value(0),  "First problem to run")
                ("num-problems",             po::value<int>()->default_value(-1), "Number of problems to run")

                ("solution-start-idx",       po::value<int>()->default_value(-1), "First solution to run")
                ("num-solutions",            po::value<int>()->default_value(-1), "Number of solutions to run")
                ("best-solution",            po::value<bool>()->default_value(false), "Best solution benchmark mode")
                ("require-selected-solution", po::value<bool>()->default_value(false), "Requires --best-solution: a problem for which "
                                                                                       "the library selects no solution is an error "
                                                                                       "(non-zero exit) and is skipped, instead of "
                                                                                       "running library solution 0.")

                ("results-file",             po::value<std::string>()->default_value("results.csv"), "File name to write results.")
                ("no-results-file",          po::value<bool>()->default_value(false),                "Write no results file (results-file is ignored).")
                ("log-file",                 po::value<std::string>(),                               "File name for output log.")
                ("log-file-append",          po::value<bool>()->default_value(false),                "Append to log file.")
                ("log-level",                po::value<LogLevel>()->default_value(LogLevel::Debug),  "Log level")

                ("library-update-file",      po::value<std::string>()->default_value(""), "File name for writing indices "
                                                                                          "and speeds suitable for updating "
                                                                                          "an existing library logic file.")
                ("library-update-comment",   po::value<bool>()->default_value(false), "Include solution name as a "
                                                                                      "comment in library update "
                                                                                      "file.")

                ("a-ops",                    vector_default_empty<TensorOp>(), "Operations applied to A.")
                ("b-ops",                    vector_default_empty<TensorOp>(), "Operations applied to B.")
                ("c-ops",                    vector_default_empty<TensorOp>(), "Operations applied to C.")
                ("d-ops",                    vector_default_empty<TensorOp>(), "Operations applied to D.")

                ("exit-on-error",            po::value<bool>()->default_value(false), "Exit run early on failed kernels or other errors.")
                ("selection-only",           po::value<bool>()->default_value(false), "Don't run any solutions, only print kernel selections.")
                ("max-workspace-size",       po::value<size_t>()->default_value(32*1024*1024), "Max workspace for training")
                ("granularity-threshold",    po::value<double>()->default_value(0.0), "Don't run a solution if total granularity is below")
                ("prediction-threshold",     po::value<double>()->default_value(2.0), "Don't run a solution if predicted performance is low")

                ("activation-type",           po::value<ActivationType>()->default_value(ActivationType::None), "An activation type")
                ("activation-no-guard",          po::value<bool>()->default_value(false), "Use activation guard to deall with nan outputs.")
                ("activation-additional-args",vector_default_empty<std::string>(), "Activation additional floating-point number arguments.")
                ("activation-enum-args",      po::value<std::vector<ActivationType>>()->default_value(std::vector<ActivationType>(1, ActivationType::None), "[]"), "Activation enum argument.")
                ("hybrid-assignment-policy", po::value<std::vector<std::string>>(), "Launch policy for a selected WorkAssignment=Hybrid kernel: Default, DynamicWorkQueue, or Auto. Default preserves the existing behavior, including the heuristic when sm_count_target is positive. Each value runs the problem once.")
                ("streamk-hybrid-mode",       po::value<std::vector<int>>(), "Legacy alias for hybrid-assignment-policy: 0=Default, 1=DynamicWorkQueue, 2=Auto. Conflicting explicit aliases are rejected.")
                ("uniform-summation-order",   po::value<int>()->default_value(-1), "Override uniform summation order setting: -1=use default, 0=off, 1=on.")
                ("use-bias",                  po::value<int>()->default_value(0), "Use bias.")
                ("bias-source",               po::value<int>()->default_value(3), "Bias source.")
                ("use-scaleAB",               po::value<std::string>()->default_value(""), "Use scaleAB.")
                ("use-scaleCD",               po::value<bool>()->default_value(false), "Use scaleCD.")
                ("use-scaleAlphaVec",         po::value<int>()->default_value(0), "Alpha support: 0=host, 1/2/3=M/N/MN vector, 5/6/7=vector plus device scalar.")
                ("device-scalar-alpha",       po::value<bool>(), "Override the runtime alpha mode; defaults to the scalar bit in use-scaleAlphaVec.")
                ("bias-type-args",            po::value<std::vector<std::string>>()->default_value(std::vector<std::string>(1, "None"), "[]"), "Bias data type args; None runs that variant with a null bias pointer.")
                ("scaleAlphaVec-type-args",   po::value<std::vector<std::string>>()->default_value(std::vector<std::string>(), "[]"), "ScaleAlphaVec data type args; None runs that variant with a null scaleAlphaVec pointer.")
                ("use-gate-residual",         po::value<bool>()->default_value(false), "Use gate residual.")
                ("gate-type-args",            po::value<std::vector<rocisa::DataType>>()->default_value(std::vector<rocisa::DataType>(1, rocisa::DataType::None), "[]"), "Gate residual data type args.")
                ("factor-dim-args",           po::value<std::vector<int>>()->default_value(std::vector<int>(1, 0), "[]"), "factor dimensions args.")
                ("icache-flush-args",         po::value<std::vector<bool>>()->default_value(std::vector<bool>(1, false), "[]"), "ICache flush args.")
                ("icache-rotate-copies",      po::value<int>()->default_value(0),
                    "Number of EXTRA hipModule_t copies of each --code-object file to load and "
                    "rotate per launch (I-cache cold-miss test). "
                    "0 = disabled, no extra copies (default). "
                    "N (>0) = load N extra copies (total = N+1 modules including the original). "
                    "-1 = auto: extras = max(inputArr.size()-1, cache-overflow term). "
                    "First term aligns with DataInit's rotating buffer cycle; "
                    "second term targets overflowing L1 I-cache: "
                    "Linux uses --icache-rotate-size*2*1024 / min(kernel_start->label_GW_End "
                    "across all --code-object); non-Linux uses --icache-rotate-size directly.")
                ("icache-rotate-size",        po::value<int>()->default_value(64),
                    "Cache budget (in KB) for the cache-overflow term of --icache-rotate-copies=-1. "
                    "Linux: effective bytes = N * 2 * 1024 (default 64 -> 128KB, ~2x typical L1 "
                    "I-cache); larger -> more copies loaded for the same per-kernel hot-path size. "
                    "Non-Linux: used directly as the extras count (no ELF parsing).")
                ("use-e",                     po::value<bool>()->default_value(false), "Use E.")
                ("use-gradient",              po::value<bool>()->default_value(false), "Use gradient.")
                ("use-user-args",             po::value<bool>()->default_value(false), "Use user argument structure as kernel input.")
                ("rotating-buffer-size",      po::value<int32_t>()->default_value(0), "Size of rotating buffer in the unit of MB.")
                ("rotating-buffer-mode",      po::value<int32_t>()->default_value(0), "Rotating mode.")
                ("output-amaxD",              po::value<bool>()->default_value(false), "Output AmaxD.")
                ("output-peerD",              po::value<bool>()->default_value(false), "Every device also stores D into the other device's D (needs --split-devices 2): both end up with the complete D.")
                ("timing-instrumentation",    po::value<bool>()->default_value(false)->implicit_value(true), "Enable detailed timing instrumentation output to stderr.")
                ("rocprof-counter",           vector_default_empty<std::string>(), "Rocprof counters.")
                ("metadata-layout",           po::value<int32_t>()->default_value(0), "Sparse Metadata Layout")
                ;
            // clang-format on

            return options;
        }

        std::shared_ptr<Hardware> GetHardware(po::variables_map const& args)
        {
            int deviceCount = 0;
            HIP_CHECK_EXC(hipGetDeviceCount(&deviceCount));

            int deviceIdx = args["device-idx"].as<int>();

            if(deviceIdx >= deviceCount)
                throw std::runtime_error(concatenate(
                    "Invalid device index ", deviceIdx, " (", deviceCount, " total found.)"));

            HIP_CHECK_EXC(hipSetDevice(deviceIdx));

            return hip::GetCurrentDevice();
        }

        std::shared_ptr<MasterSolutionLibrary<ContractionProblemGemm>>
            LoadSolutionLibrary(po::variables_map const& args)
        {
            auto filename = args["library-file"];
            if(!filename.empty())
            {
                return std::dynamic_pointer_cast<MasterSolutionLibrary<ContractionProblemGemm>>(
                    LoadLibraryFile<ContractionProblemGemm>(filename.as<std::string>()));
            }

            auto embeddedLibrary
                = std::dynamic_pointer_cast<MasterSolutionLibrary<ContractionProblemGemm>>(
                    EmbeddedLibrary<ContractionProblemGemm>::Get());

            if(embeddedLibrary != nullptr)
                return embeddedLibrary;

            throw std::runtime_error("Client must be linked with an embedded library or "
                                     "a library must be specified at runtime.");
        }

        void LoadCodeObjects(po::variables_map const& args, hip::SolutionAdapter& adapter)
        {
            auto const& filenames = args["code-object"].as<std::vector<std::string>>();
            auto        logLevel  = args["log-level"].as<LogLevel>();

            if(filenames.empty())
            {
                adapter.loadEmbeddedCodeObjects();
            }
            else
            {
                //only trigger exception when failed to load all code objects.
                bool       loaded   = false;
                hipError_t retError = hipSuccess;

                for(auto const& filename : filenames)
                {
                    hipError_t ret;

                    if(logLevel >= LogLevel::Verbose)
                        std::cout << "Loading " << filename << std::endl;
                    ret = adapter.loadCodeObjectFile(filename);

                    if(ret == hipSuccess)
                        loaded = true;
                    else
                        retError = ret;
                }

                if(!loaded)
                    HIP_CHECK_EXC(retError);
            }
        }

        template <typename T>
        T parse_num(std::string const& s)
        {
            T                  t{};
            std::istringstream ss(s);
            ss >> t;
            if(!ss && !ss.eof())
                throw std::runtime_error("Failed to parse number: " + s);
            return t;
        }

        template <typename T>
        std::vector<T> split_nums(std::string const& value)
        {
            std::vector<std::string> parts = po::split_string(value);
            std::vector<T>           rv;
            rv.reserve(parts.size());
            for(auto const& part : parts)
                if(!part.empty())
                    rv.push_back(parse_num<T>(part));
            return rv;
        }

        template <typename T>
        void parse_arg_nums(po::variables_map& args, std::string const& name)
        {
            auto inValue = args[name].as<std::vector<std::string>>();

            std::vector<std::vector<T>> outValue;
            outValue.reserve(inValue.size());
            for(auto const& str : inValue)
                outValue.push_back(split_nums<T>(str));

            args.at(name).value() = std::any(outValue);
        }

        void parse_arg_bools(po::variables_map& args, std::string const& name)
        {
            auto opts             = args[name].as<std::vector<bool>>();
            args.at(name).value() = std::any(opts);
        }

        void parse_arg_ints(po::variables_map& args, std::string const& name)
        {
            parse_arg_nums<size_t>(args, name);
        }

        void parse_arg_double(po::variables_map& args, std::string const& name)
        {
            parse_arg_nums<double>(args, name);
        }

        void parse_bias_type_args(po::variables_map& args, std::string const& name)
        {
            auto type             = args[name].as<std::vector<rocisa::DataType>>();
            args.at(name).value() = std::any(type);
        }

        // None marks a variant that runs with a null pointer; the host library has no
        // DataTypeInfo for it.
        void parse_type_args_or_none(po::variables_map& args, std::string const& name)
        {
            std::vector<rocisa::DataType> types;
            for(auto const& str : args[name].as<std::vector<std::string>>())
            {
                rocisa::DataType type = rocisa::DataType::None;
                if(str != "None" && str != "none")
                {
                    std::istringstream stream(str);
                    stream >> type;
                }
                types.push_back(type);
            }
            args.at(name).value() = std::any(types);
        }

        void parse_activation_enum_args(po::variables_map& args, std::string const& name)
        {
            auto type             = args[name].as<std::vector<ActivationType>>();
            args.at(name).value() = std::any(type);
        }

        void parse_activation_int(po::variables_map& args, std::string const& name)
        {
            auto type             = args[name].as<ActivationType>();
            args.at(name).value() = std::any(type);
        }

        template <typename T>
        void parse_arg_nums_map(po::variables_map& args, std::string const& name)
        {
            auto inValue = args[name].as<std::vector<std::string>>();

            std::map<int, int> outValue;
            for(auto const& str : inValue)
            {
                auto vec         = split_nums<T>(str);
                outValue[vec[0]] = vec[1];
            }

            args.at(name).value() = std::any(outValue);
        }

        void parse_arg_ints_map(po::variables_map& args, std::string const& name)
        {
            parse_arg_nums_map<int>(args, name);
        }

        void fix_data_types(po::variables_map& args)
        {
            auto type = args["type"].as<rocisa::DataType>();

            // These types use the same data type for all inputs/outputs, so we allow
            // using the overarching 'type' parameter.
            if(type == rocisa::DataType::Float || type == rocisa::DataType::Double
               || type == rocisa::DataType::ComplexFloat || type == rocisa::DataType::ComplexDouble
               || type == rocisa::DataType::Int32)
            {
                args.at("a-type").value()     = std::any(type);
                args.at("b-type").value()     = std::any(type);
                args.at("c-type").value()     = std::any(type);
                args.at("d-type").value()     = std::any(type);
                args.at("alpha-type").value() = std::any(type);
                args.at("beta-type").value()  = std::any(type);
            }
        }

        po::variables_map parse_args(int argc, const char* argv[])
        {
            auto options = all_options();

            po::variables_map args;
            po::store(po::parse_command_line(argc, argv, options), args);
            po::notify(args);

            if(args.count("help"))
            {
                std::cout << options << std::endl;
                exit(1);
            }

            if(args.count("config-file"))
            {
                auto configFiles = args["config-file"].as<std::vector<std::string>>();
                for(auto filename : configFiles)
                {
                    std::cout << "loading config file " << filename << std::endl;
                    std::ifstream file(filename.c_str());
                    if(file.bad())
                        throw std::runtime_error(concatenate("Could not open ", filename));
                    po::store(po::parse_config_file(file, options), args);
                }
            }

#if !(TENSILELITE_CLIENT_ENABLE_ROCPROFSDK)
            if(args["rocprof-counter"].as<std::vector<std::string>>().size())
            {
                throw std::runtime_error("rocprof-counter is provided but client is not built with -DTENSILELITE_CLIENT_ENABLE_ROCPROFSDK.");
            }
#endif
            // Only TopSolutionIterator, which --best-solution selects, reads the option; without
            // it the check would silently not run.
            if(args["require-selected-solution"].as<bool>() && !args["best-solution"].as<bool>())
                throw std::runtime_error(
                    "--require-selected-solution applies only with --best-solution");
            fix_data_types(args);

            parse_arg_ints(args, "problem-size");
            parse_arg_ints(args, "a-strides");
            parse_arg_ints(args, "b-strides");
            parse_arg_ints(args, "c-strides");
            parse_arg_ints(args, "d-strides");
            parse_arg_ints(args, "e-strides");
            parse_arg_ints(args, "bias-strides");
            parse_type_args_or_none(args, "bias-type-args");
            parse_type_args_or_none(args, "scaleAlphaVec-type-args");
            parse_arg_ints(args, "gate-strides");
            parse_bias_type_args(args, "gate-type-args");
            parse_activation_int(args, "activation-type");
            parse_activation_enum_args(args, "activation-enum-args");
            parse_arg_double(args, "activation-additional-args");
            parse_arg_bools(args, "icache-flush-args");
            // std::cout << "Pasring parse_arg_ints_map()" << std::endl;
            parse_arg_ints_map(args, "prob-sol-map");
            return args;
        }

#if defined(__linux__)
        // Parse the AMDGPU ELF code object at `coPath` and return the smallest
        // distance (in bytes) from any FUNC/GLOBAL kernel-entry symbol to its
        // corresponding `label_GW_End` LOCAL symbol. This is a Tensile-specific
        // proxy for "I-cache hot-path size of the smallest kernel": label_GW_End
        // marks the first global-write-epilogue exit, which roughly bounds the
        // code that a launch executes through during the main compute path.
        //
        // Returns 0 when the file can't be opened, isn't ELF64, parsing fails,
        // or no FUNC+GLOBAL / label_GW_End symbol pairing is found.
        //
        // Linux-only (uses <elf.h>). Non-Linux build paths use the raw
        // --icache-rotate-size value instead.
        std::uintmax_t getMinKernelSizeToGwEnd(std::string const& coPath)
        {
            std::ifstream f(coPath, std::ios::binary);
            if(!f)
                return 0;

            Elf64_Ehdr eh{};
            f.read(reinterpret_cast<char*>(&eh), sizeof(eh));
            if(!f
               || std::memcmp(eh.e_ident, ELFMAG, SELFMAG) != 0
               || eh.e_ident[EI_CLASS] != ELFCLASS64)
                return 0;

            // Read all section headers.
            std::vector<Elf64_Shdr> shdrs(eh.e_shnum);
            f.seekg(eh.e_shoff);
            f.read(reinterpret_cast<char*>(shdrs.data()),
                   static_cast<std::streamsize>(eh.e_shnum * sizeof(Elf64_Shdr)));
            if(!f)
                return 0;

            // Find .symtab and its linked string table (sh_link).
            Elf64_Shdr const* symSh = nullptr;
            for(auto const& sh : shdrs)
                if(sh.sh_type == SHT_SYMTAB)
                {
                    symSh = &sh;
                    break;
                }
            if(!symSh
               || symSh->sh_link >= shdrs.size()
               || symSh->sh_size == 0
               || symSh->sh_size % sizeof(Elf64_Sym) != 0)
                return 0;

            auto const& strSh = shdrs[symSh->sh_link];

            // Read string table.
            std::vector<char> strs(strSh.sh_size);
            f.seekg(strSh.sh_offset);
            f.read(strs.data(), static_cast<std::streamsize>(strSh.sh_size));
            if(!f)
                return 0;

            // Read symbol table.
            auto const             symCount = symSh->sh_size / sizeof(Elf64_Sym);
            std::vector<Elf64_Sym> syms(symCount);
            f.seekg(symSh->sh_offset);
            f.read(reinterpret_cast<char*>(syms.data()),
                   static_cast<std::streamsize>(symSh->sh_size));
            if(!f)
                return 0;

            // Collect kernel entry addresses (FUNC + GLOBAL) and label_GW_End
            // addresses (we match by name; some toolchains emit different binds).
            std::vector<std::uint64_t> kernelStarts;
            std::vector<std::uint64_t> gwEndAddrs;
            for(auto const& s : syms)
            {
                if(s.st_name >= strs.size())
                    continue;
                char const*   name = &strs[s.st_name];
                unsigned char type = ELF64_ST_TYPE(s.st_info);
                unsigned char bind = ELF64_ST_BIND(s.st_info);

                if(type == STT_FUNC && bind == STB_GLOBAL)
                    kernelStarts.push_back(s.st_value);
                else if(std::strcmp(name, "label_GW_End") == 0)
                    gwEndAddrs.push_back(s.st_value);
            }

            if(kernelStarts.empty() || gwEndAddrs.empty())
                return 0;

            std::sort(kernelStarts.begin(), kernelStarts.end());

            // For each label_GW_End, the owning kernel is the one with the
            // largest start address <= this end address.
            std::uintmax_t minSize = std::numeric_limits<std::uintmax_t>::max();
            for(auto end : gwEndAddrs)
            {
                auto it = std::upper_bound(kernelStarts.begin(),
                                           kernelStarts.end(),
                                           end);
                if(it == kernelStarts.begin())
                    continue;
                std::uint64_t start = *(it - 1);
                if(end <= start)
                    continue;
                auto sz = static_cast<std::uintmax_t>(end - start);
                if(sz < minSize)
                    minSize = sz;
            }

            return (minSize == std::numeric_limits<std::uintmax_t>::max())
                       ? std::uintmax_t{0}
                       : minSize;
        }
#endif // defined(__linux__)

        void checkFusedA2AArgs(po::variables_map const& args)
        {
            const int toValidate = args["num-elements-to-validate"].as<int>();
            if(toValidate > 0)
                throw std::runtime_error(
                    concatenate("[fused-a2a] --num-elements-to-validate=",
                                toValidate,
                                " is not supported. Use -1 for all, 0 for none."));
            for(auto name : {"init-a", "init-b"})
                if(!IsRandomLike(args[name].as<InitMode>()))
                    throw std::runtime_error(
                        concatenate("[fused-a2a] --",
                                    name,
                                    " must be Random, RandomNarrow, RandomNegPosLimited or "
                                    "UniformLowPrecision; got ",
                                    args[name].as<InitMode>()));
            if(args["device-idx"].as<int>() != 0)
                throw std::runtime_error(
                    "[fused-a2a] only --device-idx=0 is supported. Use HIP_VISIBLE_DEVICES to "
                    "pick the set.");
            auto const& flush = args["icache-flush-args"].as<std::vector<bool>>();
            if(std::find(flush.begin(), flush.end(), true) != flush.end())
                throw std::runtime_error(
                    "[fused-a2a] --icache-flush-args is not supported; leave it at false.");
            if(args["fused-a2a-drain-recv"].as<int>() == 0)
                throw std::runtime_error(
                    "[fused-a2a] --fused-a2a-drain-recv=0 is not supported; leave it at 1.");
            if(args["fused-a2a-drain-send"].as<int>() == 0)
                throw std::runtime_error(
                    "[fused-a2a] --fused-a2a-drain-send=0 is not supported; leave it at 1.");
            if(args["use-user-args"].as<bool>())
                throw std::runtime_error("[fused-a2a] --use-user-args is not supported.");
            if(!args["library-update-file"].as<std::string>().empty())
                throw std::runtime_error("[fused-a2a] --library-update-file is not supported.");
            if(args["fused-a2a"].as<FusedA2A>() == FusedA2A::A2AGemm
               && args["batch-mode"].as<int>() != 0)
                throw std::runtime_error(
                    "[fused-a2a] A2AGemm supports only --batch-mode=0 (strided).");
            if(args["rotating-buffer-size"].as<int32_t>() > 0
               && args["rotating-buffer-mode"].as<int32_t>() == 1)
                throw std::runtime_error(
                    "[fused-a2a] --rotating-buffer-mode=1 is not supported; use mode 0.");
            if(!args["world-filter"].as<std::vector<int>>().empty()
               && !args["prob-sol-map"].as<std::map<int, int>>().empty())
                throw std::runtime_error(
                    "[fused-a2a] --world-filter cannot be combined with --prob-sol-map.");
        }

        // Make idle OpenMP workers sleep as soon as a parallel region ends, unless the user set
        // KMP_BLOCKTIME. With libomp's default (200 ms) the workers left over from the CPU
        // reference and data initialization spin on the cores the main thread needs for the
        // per-solution loop. kmp_set_blocktime is a libomp extension: other OpenMP runtimes and
        // Windows builds keep their default.
        void disableOpenMPIdleSpin()
        {
#if defined(_OPENMP) && defined(KMP_VERSION_MAJOR) && !defined(_WIN32)
            auto const* blocktime = std::getenv("KMP_BLOCKTIME");
            if(blocktime == nullptr)
                kmp_set_blocktime(0);

            std::clog << "OpenMP: KMP_VERSION_MAJOR=" << KMP_VERSION_MAJOR
                      << ", blocktime=" << kmp_get_blocktime()
                      << ", max_threads=" << omp_get_max_threads()
                      << ", KMP_BLOCKTIME=" << (blocktime ? blocktime : "<unset>") << '\n';
#elif defined(_OPENMP)
            std::clog << "OpenMP: _OPENMP=" << _OPENMP << ", blocktime control unavailable\n";
#else
            std::clog << "OpenMP: disabled\n";
#endif
        }

        // Sets MPOL_LOCAL on the calling thread; only threads created after this inherit it.
        void useLocalMemoryPolicy()
        {
#if defined(__linux__)
            if(syscall(SYS_set_mempolicy, MPOL_LOCAL, nullptr, 0) == 0)
            {
                std::clog << "NUMA: mempolicy=local" << std::endl;
                std::ifstream status("/proc/self/status");
                for(std::string line; std::getline(status, line);)
                    if(line.rfind("Threads:", 0) == 0 && std::stoi(line.substr(8)) > 1)
                        std::cerr << "warning: other threads were already running and keep the"
                                  << " default NUMA policy" << std::endl;
                return;
            }
            const int err = errno;
            std::cerr << "warning: set_mempolicy(MPOL_LOCAL) -> errno " << err
                      << "; automatic NUMA balancing still applies"
                      << " (in a container, add --cap-add SYS_NICE)" << std::endl;
#endif
        }

    } // namespace Client
} // namespace TensileLite

constexpr size_t kProfilerRuns = TENSILELITE_CLIENT_ENABLE_ROCPROFSDK;

int main(int argc, const char* argv[])
{
    // One-line identity queries. They touch no GPU, so callers can run them
    // anywhere, under a short timeout, before using the client.
    if(argc == 2)
    {
        std::string_view const query(argv[1]);
        char const*            answer = nullptr;
        if(query == "--version")
            answer = TENSILELITE_CLIENT_VERSION;
        else if(query == "--source-revision")
            answer = TENSILELITE_CLIENT_SOURCE_REVISION;
        else if(query == "--build-rocm")
            answer = TENSILELITE_CLIENT_BUILD_ROCM;
        if(answer)
        {
            std::cout << answer << '\n';
            return 0;
        }
    }

    using namespace TensileLite;
    using namespace TensileLite::Client;

    // Initialize the OpenMP runtime and log its settings before mainStart so this work
    // belongs to process startup rather than main_parse_args.
    disableOpenMPIdleSpin();

    auto const mainStart     = TimingClock::now();
    auto const mainStartWall = std::chrono::system_clock::now();

    // Declared first => destroyed last among main()'s locals. Stamps the wall clock once
    // every local (dataInit, library, hip buffers, ...) has been destroyed so the Python
    // side can separate "locals destruction" from "static destruction / process exit".
    struct LocalsDestroyedStamp
    {
        ~LocalsDestroyedStamp()
        {
            if(g_timingInstrumentationEnabled)
            {
                auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                              std::chrono::system_clock::now().time_since_epoch())
                              .count();
                std::clog << "TIMING_TS:main_locals_destroyed:" << ns << "\n";
                std::clog.flush();
            }
        }
    } localsDestroyedStamp;

    auto args = parse_args(argc, argv);
    auto const argsParsed = TimingClock::now();

    if(args.count("numa-bind") ? args["numa-bind"].as<int>() != 0
                               : args["fused-a2a"].as<FusedA2A>() != FusedA2A::Disabled)
        useLocalMemoryPolicy();

    // Enable timing instrumentation if requested
    g_timingInstrumentationEnabled = args["timing-instrumentation"].as<bool>();

    // Set srand
    unsigned int seed = args["init-seed"].as<unsigned int>();
    if(seed == 0)
    {
        seed = time(NULL);
    }
    std::cout << std::endl << "srand seed is set to " << seed << std::endl << std::endl;
    srand(seed);

    // Timing buffer is initialized before the problem factory so timers inside it work.
    auto const preCalibration = TimingClock::now();
    initTimingBuffer();
    calibrateTimingOverhead();
    auto const calibrated = TimingClock::now();

    // --split-devices: check the split arguments before ClientProblemFactory slices the problems
    // with them.
    {
        auto const placement = args["split-placement"].as<std::string>();
        auto const splitDim  = args["split-dim"].as<std::string>();
        const bool split     = args["split-devices"].as<int>() > 1;
        // --split-dim first: the placement rules depend on it.
        if(split && splitDim != "M" && splitDim != "N")
            throw std::runtime_error("--split-dim must be M or N");
        if(split)
        {
            auto const& a = args["split-align"].as<std::string>();
            if(a != "auto" && a != "off" && a != "force")
                throw std::runtime_error("--split-align must be auto, off or force");
        }
        // The format is checked even without a split; the sharing rules only apply to one.
        auto const err = split ? splitPlacementError(placement, splitDim == "N")
                               : splitPlacementFormatError(placement);
        if(!err.empty())
            throw std::runtime_error(err);
        if(args["output-peerD"].as<bool>()
           && (args["split-devices"].as<int>() != 2 || placement[3] != 'R'))
            throw std::runtime_error("--output-peerD needs --split-devices 2 and a replicated D");
    }

    ClientProblemFactory problemFactory(args);
    auto const factoryDone = TimingClock::now();
    // These happen before the timing buffer exists; record them now.
    if(g_timingInstrumentationEnabled)
    {
        g_timingBuffer.push_back(TimingRec{
            "main_parse_args",
            std::chrono::duration<double, std::milli>(argsParsed - mainStart).count()});
        g_timingBuffer.push_back(TimingRec{
            "main_timing_calibration",
            std::chrono::duration<double, std::milli>(calibrated - preCalibration).count()});
        g_timingBuffer.push_back(TimingRec{
            "main_problem_factory",
            std::chrono::duration<double, std::milli>(factoryDone - calibrated).count()});
    }

    const FusedA2A fusedMode = args["fused-a2a"].as<FusedA2A>();
    bool           fusedA2A  = fusedMode != FusedA2A::Disabled;
    if(fusedA2A)
        checkFusedA2AArgs(args);
    auto const& worldFilter = args["world-filter"].as<std::vector<int>>();
    if(!fusedA2A && !worldFilter.empty())
        throw std::runtime_error("--world-filter applies only with --fused-a2a");
    if(fusedMode != FusedA2A::A2AGemm && args["a2a-staging-keep"].as<bool>())
        throw std::runtime_error("--a2a-staging-keep applies only with --fused-a2a A2AGemm");
    if(!fusedA2A && args.count("fused-a2a-sdma-rotate"))
        throw std::runtime_error("--fused-a2a-sdma-rotate applies only with --fused-a2a");

    auto problems        = problemFactory.problems();
    int  firstProblemIdx = args["problem-start-idx"].as<int>();
    int  numProblems     = args["num-problems"].as<int>();
    if(numProblems < 0)
        numProblems = problems.size();
    int lastProblemIdx = firstProblemIdx + numProblems - 1;

    std::vector<int> problemIdxs;
    for(int i = firstProblemIdx; i <= lastProblemIdx; i++)
        if(worldFilter.empty()
           || std::count(worldFilter.begin(), worldFilter.end(), (int)problems[i]->world()))
            problemIdxs.push_back(i);

    std::shared_ptr<Hardware>                   hardware;
    std::vector<std::shared_ptr<DeviceContext>> devices;
    {
        ScopedTimer timer("hip_initialization");
        hardware     = GetHardware(args);
        const bool fusedA2ADirect = fusedMode != FusedA2A::GemmRS
                                    && hardware->archName().find("gfx1250") != std::string::npos;
        size_t world = 1;
        for(int i : problemIdxs)
            world = std::max<size_t>(world, problems[i]->world());
        if(fusedA2A)
        {
            int deviceCount = 0;
            HIP_CHECK_EXC(hipGetDeviceCount(&deviceCount));
            if(world > (size_t)deviceCount)
                throw std::runtime_error(concatenate("[fused-a2a] the selected problems need ",
                                                     world,
                                                     " devices, found ",
                                                     deviceCount,
                                                     ". Narrow them with --world-filter."));
        }
        int splitM = args["split-devices"].as<int>();
        if(splitM < 1)
            throw std::runtime_error("--split-devices must be >= 1");
        if(splitM > 1 && fusedA2A)
            throw std::runtime_error("--split-devices cannot be combined with --fused-a2a");
        if(splitM > 1 && args["use-user-args"].as<bool>())
            throw std::runtime_error("--split-devices does not support --use-user-args");
        if(splitM > 1 && args["grouped-gemm"].as<bool>())
            throw std::runtime_error("--split-devices does not support --grouped-gemm");
        // With C = D each device's C is redirected to its own zeroed full-size D, so beta * C would
        // read zeros: the combination is not supported.
        if(splitM > 1 && args["c-equal-d"].as<bool>())
            throw std::runtime_error("--split-devices does not support --c-equal-d");
        // Each device's D is replaced by an exact-size full output, which has none of the
        // padding (and no maxElements metadata) that the bounds check puts around D.
        if(splitM > 1 && args["bounds-check"].as<BoundsCheckMode>() != BoundsCheckMode::Disable)
            throw std::runtime_error("--split-devices does not support --bounds-check");
        if(splitM > 1 && args["best-solution"].as<bool>())
            throw std::runtime_error(
                "--split-devices needs the all-solutions run (not --best-solution): a "
                "library-selected solution is not checked against each slice");
        if(splitM > 1)
            world = splitM;

        if(splitM > 1)
        {
            int deviceCount = 0;
            HIP_CHECK_EXC(hipGetDeviceCount(&deviceCount));
            if(args["device-idx"].as<int>() + splitM > deviceCount)
                throw std::runtime_error(concatenate("--split-devices=",
                                                     splitM,
                                                     " needs devices ",
                                                     args["device-idx"].as<int>(),
                                                     "..",
                                                     args["device-idx"].as<int>() + splitM - 1,
                                                     " but only ",
                                                     deviceCount,
                                                     " are visible"));
        }

        std::vector<int> deviceIds(world);
        std::iota(deviceIds.begin(), deviceIds.end(), args["device-idx"].as<int>());
        const int sdmaRotate = args.count("fused-a2a-sdma-rotate")
                                   ? args["fused-a2a-sdma-rotate"].as<int>()
                                   : kFusedA2ASdmaRotateDefault;
        for(int id : deviceIds)
            devices.push_back(
                std::make_shared<DeviceContext>(id,
                                                args["use-default-stream"].as<bool>(),
                                                fusedA2A ? kCommFlagsBytes : 0,
                                                fusedA2A ? deviceIds : std::vector<int>{},
                                                sdmaRotate,
                                                fusedA2ADirect));
    }
    std::shared_ptr<DeviceContext>              device0 = devices[0];
    std::vector<std::shared_ptr<DeviceContext>> active;

    std::shared_ptr<MasterSolutionLibrary<ContractionProblemGemm>> library;
    {
        ScopedTimer timer("library_loading");
        library = LoadSolutionLibrary(args);
        if(!library)
            throw std::runtime_error("Failed to load solution library");
    }

    auto filename = args["library-file"].as<std::string>();

    size_t      directoryPos     = filename.rfind('/');
    std::string libraryDirectory = filename;
    if(directoryPos != std::string::npos)
        libraryDirectory.resize(directoryPos + 1);
    else
        libraryDirectory = '.';

    // A failed primary code-object load may ask the adapter to reload its
    // helper HSACOs. Record that context before the first load can enter the
    // recovery path; actual helper loading remains below.
    forEachDevice(devices, [&](DeviceContext& ctx) {
        ctx.adapter->setLazyLoadingContext(hardware->archName(), libraryDirectory);
    });
#if TENSILELITE_CLIENT_ENABLE_ROCPROFSDK
    RocProfiler::getInstance().start();
#endif
    {
        ScopedTimer timer("code_object_loading");
        forEachDevice(devices, [&](DeviceContext& ctx) { LoadCodeObjects(args, *ctx.adapter); });
    }

    // I-cache rotation: load N extra independent hipModule_t copies of every
    // --code-object so each launch can use a different copy (different device PC).
    // --icache-rotate-copies=0 (default) = no extra copies, no rotation.
    // --icache-rotate-copies=N (N>0)     = load N extras (total = N+1 modules).
    {
        int icacheRotateCopies = args["icache-rotate-copies"].as<int>();
        if(icacheRotateCopies > 0)
        {
            ScopedTimer timer("icache_rotate_extra_copies_loading");
            auto const& filenames = args["code-object"].as<std::vector<std::string>>();
            forEachDevice(devices, [&](DeviceContext& ctx) {
                for(auto const& filename : filenames)
                    HIP_CHECK_EXC(
                        ctx.adapter->loadCodeObjectFileExtraCopies(filename, icacheRotateCopies));
            });
            std::cout << "Loaded " << icacheRotateCopies
                      << " extra rotation copies of each --code-object for I-cache test"
                      << " (total = " << (icacheRotateCopies + 1) << " modules)"
                      << std::endl;
        }
    }
#if TENSILELITE_CLIENT_ENABLE_ROCPROFSDK
    RocProfiler::getInstance().stop();
#endif

    {
        ScopedTimer timer("lazy_loading_init");
        forEachDevice(devices, [&](DeviceContext& ctx) {
            auto result
                = ctx.adapter->initializeLazyLoading(hardware->archName(), libraryDirectory);
            if(result != hipSuccess)
                throw std::runtime_error("Lazy loading failed. (" + std::to_string(int(result))
                                         + ").");
        });
    }

    // I-cache rotation (explicit --icache-rotate-copies=N): the main --code-object
    // rotation copies were loaded above (before lazy-load init), but the helper
    // bundle (Kernels.so) only becomes available in m_modules after
    // initializeLazyLoading. Mirror it into the rotation slots now so helper
    // kernels (PostGSU / betaOnly / reduction / conversion) resolve under rotation.
    {
        int icacheRotateCopies = args["icache-rotate-copies"].as<int>();
        if(icacheRotateCopies > 0)
            forEachDevice(devices, [&](DeviceContext& ctx) {
                HIP_CHECK_EXC(ctx.adapter->loadHelperKernelExtraCopies(icacheRotateCopies));
            });
    }

    bool        gpuTimer         = args["use-gpu-timer"].as<bool>();
    bool        runKernels       = !args["selection-only"].as<bool>();
    bool        exitOnError      = args["exit-on-error"].as<bool>();
    bool        groupedGemm      = args["grouped-gemm"].as<bool>();
    const auto& icacheFlushArgs  = args["icache-flush-args"].as<std::vector<bool>>();

    float skip_slow_solution_ratio = args["skip-slow-solution-ratio"].as<float>();
    if(skip_slow_solution_ratio > 1.0 || skip_slow_solution_ratio < 0.0)
    {
        std::cout << "Invalid Skip Slow Solution Ratio: " << skip_slow_solution_ratio << std::endl;
        std::cout << "Please Set Valid Ratio : (0.0 ~ 1.0)." << std::endl;
        exit(1);
    }

    // Only BenchmarkTimer reads the warmup timing events; without a reader the warmups are
    // launched without events and the listeners get empty event sets.
    bool const warmupEvents = BenchmarkTimer::readsWarmupEvents(args);

    {
        // Re-seed before data init: HIP runtime init above may consume rand() non-deterministically
        srand(seed);
        ScopedTimer timer("data_init_setup");
        forEachDeviceIndexed(devices, [&](DeviceContext& ctx, size_t d) {
            // Each device sizes its buffers for its own slice of M (the full problem when the
            // split is off).
            ctx.dataInit
                = std::make_shared<DataInitialization>(args, problemFactory.sliceFactory(d));
            ctx.dataInit->setSlice(&problemFactory, d);
        });
    }

    std::shared_ptr<SolutionIterator> solutionIterator;
    {
        ScopedTimer timer("solution_iterator_setup");
        solutionIterator = SolutionIterator::Default(library, hardware, args);
    }

    MetaRunListener listeners;
    std::shared_ptr<BenchmarkTimer>        benchmarkTimer;
    std::shared_ptr<SynchronizerValidator> synchronizerValidator;
    float                                  flushTimeMs{};

    {
        ScopedTimer timer("listener_setup");
        for(auto const& ctx : devices)
            listeners.addListener(ctx->dataInit);
        solutionIterator->setSplit(&problemFactory);
        listeners.addListener(solutionIterator);
        listeners.addListener(std::make_shared<ProgressListener>(args));

        if(runKernels)
        {
            bool hasIcacheFlush
                = std::any_of(begin(icacheFlushArgs), end(icacheFlushArgs), [](auto i) { return i; });
            flushTimeMs
                = hasIcacheFlush ? estimate_flush_kernel_time(device0->stream, gpuTimer) : 0.f;
            // Before ReferenceValidator: postSolution runs listeners in
            // reverse, so the dirty-buffer verdict lands after the reference
            // one rather than being overwritten by it.
            synchronizerValidator = std::make_shared<SynchronizerValidator>(args);
            auto referenceValidator = std::make_shared<ReferenceValidator>(args);
            synchronizerValidator->setSplit(&problemFactory);
            referenceValidator->setSplit(&problemFactory);
            listeners.addListener(synchronizerValidator);
            listeners.addListener(referenceValidator);
            benchmarkTimer = std::make_shared<BenchmarkTimer>(args, *hardware, flushTimeMs * 1000);
            benchmarkTimer->setSplit(&problemFactory);
            listeners.addListener(benchmarkTimer);
            listeners.addListener(std::make_shared<HardwareMonitorListener>(args));
#if TENSILELITE_CLIENT_ENABLE_ROCPROFSDK
            if (!args["rocprof-counter"].as<std::vector<std::string>>().empty())
                listeners.addListener(Profiler::Default(args));
#endif
        }
    }

    std::shared_ptr<MetaResultReporter> reporters;
    {
        ScopedTimer timer("reporter_setup");
        reporters = std::make_shared<MetaResultReporter>();
        reporters->addReporter(PerformanceReporter::Default(args));

        // PerformanceReporter needs to be called before these two, or else values
        // will be missing
        reporters->addReporter(LogReporter::Default(args));
        reporters->addReporter(ResultFileReporter::Default(args));
        reporters->addReporter(LibraryUpdateReporter::Default(args));

        if(args.count("log-file"))
        {
            std::string filename = args["log-file"].as<std::string>();
            auto        logFile  = std::make_shared<std::ofstream>(
                filename.c_str(), args["log-file-append"].as<bool>() ? std::ios::app : std::ios::out);

            reporters->addReporter(LogReporter::Default(args, logFile, LogLevel::Normal));
        }

        listeners.setReporter(reporters);
        listeners.setDevices(&active);
    }

    // ReferenceValidator validator(args, dataInit);
    // BenchmarkTimer timer(args);

    reporters->report(ResultKey::ProblemCount, problemFactory.problems().size());

    // --split-devices: every device holds a full-size D and writes its slice at the slice's final
    // offset with the full strides, into its own memory. Nothing is written to a peer; an
    // all-gather would copy each slice region into the peers' D at the same offset.
    std::vector<std::vector<std::shared_ptr<void>>> fullOutputs; // [device][rotating slot]
    // Pointer-array batches: the kernels take one pointer per batch (batchA/B/C/D) instead of the
    // scalar pointers, so every redirected D also needs its own pointer array on the device.
    std::vector<std::vector<std::shared_ptr<void>>> fullBatchD; // [device][rotating slot]
    // One counter per device, in host memory every device can reach. Joined run (the default):
    // after its slice of a launch a device's stream writes the launch number into its counter,
    // then waits until the other devices' counters have reached it (see launchAll).
    // --split-free-run has no join and no counters. Created here and not at the first launch, so
    // that a launch only enqueues.
    std::vector<std::shared_ptr<void>> joinCounters; // [device]
    uint64_t                           joinLaunch = 0;
    const bool joinSplit = problemFactory.numSlices() > 1 && !args["split-free-run"].as<bool>();
    if(joinSplit)
        for(auto const& ctx : devices)
        {
            ScopedDevice device(ctx->deviceId);
            int          canWait = 0;
            HIP_CHECK_EXC(hipDeviceGetAttribute(
                &canWait, hipDeviceAttributeCanUseStreamWaitValue, ctx->deviceId));
            if(!canWait)
                throw std::runtime_error(
                    "--split-devices joins the devices with hipStreamWaitValue64, which device "
                    + std::to_string(ctx->deviceId) + " does not support; use --split-free-run");
            void* word = nullptr;
            HIP_CHECK_EXC(hipHostMalloc(
                &word, sizeof(uint64_t), hipHostMallocCoherent | hipHostMallocPortable));
            *static_cast<uint64_t*>(word) = 0;
            joinCounters.emplace_back(word, [](void* q) { static_cast<void>(hipHostFree(q)); });
        }
    auto attachFullOutput = [&](ContractionProblem* problem, size_t firstSlot, size_t endSlot) {
        if(problemFactory.numSlices() < 2)
            return;
        auto const* full = dynamic_cast<ContractionProblemGemm const*>(problem);
        if(full == nullptr)
            throw std::runtime_error("--split-devices needs a plain GEMM problem");
        const size_t bytes = static_cast<size_t>(full->d().totalAllocatedElements()
                                                 * full->d().elementBytes());
        // R = every device has its own copy, S = one copy that the other devices use.
        auto const placement = args["split-placement"].as<std::string>();
        auto const shared    = [&](size_t tensor) { return placement[tensor] == 'S'; };
        // A shared D is the first device's. The only shared input is the operand the split does not
        // cut, the same size on every device, so the last device's copy is simply the one used.
        // ReferenceValidator uses the same owner for its reference data.
        const size_t inputOwner  = devices.size() - 1;
        const bool   sharedInput = shared(0) || shared(1) || shared(2);
        // The other devices reach a shared tensor over peer access. An OutputPeerD kernel also
        // writes the other device's D, so every device needs access to every other one.
        if(placement.find('S') != std::string::npos || full->outputPeerD())
            for(size_t d = 0; d < devices.size(); d++)
                for(size_t other = 0; other < devices.size(); other++)
                {
                    const bool toSharedD     = shared(3) && other == 0;
                    const bool toSharedInput = sharedInput && other == inputOwner;
                    if(other == d || (!full->outputPeerD() && !toSharedD && !toSharedInput))
                        continue;
                    ScopedDevice device(devices[d]->deviceId);
                    hipError_t   pe = hipDeviceEnablePeerAccess(devices[other]->deviceId, 0);
                    if(pe != hipSuccess && pe != hipErrorPeerAccessAlreadyEnabled)
                        HIP_CHECK_EXC(pe);
                    static_cast<void>(hipGetLastError());
                }
        const bool pointerArray
            = full->batchMode() == ContractionProblemGemm::BATCHMODE::POINTER_ARRAY
              || !full->stridedBatched();
        fullOutputs.resize(devices.size());
        fullBatchD.resize(devices.size());
        std::vector<size_t> sliceBytes(devices.size(), 0);
        for(size_t d = 0; d < devices.size(); d++)
        {
            const int    id     = devices[d]->deviceId;
            ScopedDevice device(id);
            auto const   freeOnDevice = [id](void* q) {
                int previous = 0;
                static_cast<void>(hipGetDevice(&previous));
                static_cast<void>(hipSetDevice(id));
                static_cast<void>(hipFree(q));
                static_cast<void>(hipSetDevice(previous));
            };
            auto&        slots = fullOutputs[d];
            const bool   clears = slots.size() < endSlot && !(d > 0 && shared(3));
            while(slots.size() < endSlot && !(d > 0 && shared(3)))
            {
                void* p = nullptr;
                HIP_CHECK_EXC(hipMalloc(&p, bytes));
                HIP_CHECK_EXC(hipMemset(p, 0, bytes));
                slots.emplace_back(p, freeOnDevice);
            }
            // Only this device's streams are ordered after the clear, and another device writes
            // into this D (a shared D, or the peer D of OutputPeerD): the clear must be done before
            // any launch, or it can land on top of that device's results.
            if(clears)
                HIP_CHECK_EXC(hipDeviceSynchronize());
            // D keeps the full strides in every slice, so its batches sit at the same distance
            // from the slice's start on every device.
            std::vector<size_t> batchOffsets;
            if(pointerArray)
                batchOffsets = problemFactory.sliceBatchOffsets(
                    problem, d, ContractionProblemGemm::TENSOR::D);
            auto& batchArrays = fullBatchD[d];
            while(pointerArray && batchArrays.size() < endSlot)
            {
                void* p = nullptr;
                HIP_CHECK_EXC(
                    hipMalloc(&p, std::max<size_t>(1, batchOffsets.size()) * sizeof(void*)));
                batchArrays.emplace_back(p, freeOnDevice);
            }
            const size_t offsetBytes = static_cast<size_t>(
                problemFactory.sliceOffsetInD(problem, d) * full->d().elementBytes());
            sliceBytes[d] = offsetBytes;
            for(size_t r = firstSlot; r < endSlot; r++)
            {
                auto& inputs = dynamic_cast<ContractionInputs&>(*devices[d]->inputArr[r]);
                auto& dBase  = d > 0 && shared(3) ? fullOutputs[0][r] : slots[r];
                void* dest   = static_cast<char*>(dBase.get()) + offsetBytes;
                const bool inPlace = inputs.c == inputs.d;
                if(inPlace)
                    inputs.c = dest;
                inputs.d = dest;
                if(pointerArray)
                {
                    // One pointer per batch into the redirected D, kept on this device.
                    std::vector<void*> batches;
                    for(size_t offset : batchOffsets)
                        batches.push_back(static_cast<char*>(dest) + offset);
                    HIP_CHECK_EXC(hipMemcpy(batchArrays[r].get(),
                                            batches.data(),
                                            batches.size() * sizeof(void*),
                                            hipMemcpyHostToDevice));
                    inputs.batchD = static_cast<void* const*>(batchArrays[r].get());
                    if(inPlace)
                        inputs.batchC = static_cast<void const* const*>(batchArrays[r].get());
                }
                if(d != inputOwner && sharedInput)
                {
                    // A shared tensor is read through the owner's pointers, and through its batch
                    // pointer array. This loop never changes the owner's A, B or C (its C is not
                    // in place: --c-equal-d is refused with a split).
                    auto const& owner = dynamic_cast<ContractionInputs const&>(
                        *devices[inputOwner]->inputArr[r]);
                    if(shared(0))
                    {
                        inputs.a      = owner.a;
                        inputs.batchA = owner.batchA;
                        inputs.scaleA = owner.scaleA;
                        inputs.mxsa   = owner.mxsa;
                    }
                    if(shared(1))
                    {
                        inputs.b      = owner.b;
                        inputs.batchB = owner.batchB;
                        inputs.scaleB = owner.scaleB;
                        inputs.mxsb   = owner.mxsb;
                    }
                    if(shared(2) && !inPlace)
                    {
                        inputs.c      = owner.c;
                        inputs.batchC = owner.batchC;
                    }
                }
            }
        }
        // OutputPeerD: device d also stores its slice into the other device's full D, at the
        // same offset, so each ends up with the complete D.
        if(full->outputPeerD())
            for(size_t d = 0; d < devices.size(); d++)
            {
                const size_t peer = (d + 1) % devices.size();
                for(size_t r = firstSlot; r < endSlot; r++)
                {
                    auto& inputs = dynamic_cast<ContractionInputs&>(*devices[d]->inputArr[r]);
                    inputs.peerD = static_cast<char*>(fullOutputs[peer][r].get()) + sliceBytes[d];                }
            }
    };

    bool  useUserArgs = args["use-user-args"].as<bool>();
    void* dUA         = nullptr;
    void* dUAHost     = nullptr;

    if(Debug::Instance().getBenchmark())
    {
        std::stringstream ss;
        static_cast<void>(benchmarkAllocation(ss));
        std::cout << ss.str();
    }

    while(listeners.needMoreBenchmarkRuns())
    {
        listeners.preBenchmarkRun();
        const auto flushGridSize = flush_grid_size();
        for(auto icacheFlush : icacheFlushArgs)
        {
            benchmarkTimer->setIFlushTimeUs(icacheFlush ? flushTimeMs * 1000 : 0.f);

            // I-cache rotation counter: rotationLaunchIdx
            // for scope across all problem / iterations, accumulate continuously
            // to avoid starting from copy 0 for each problem
            size_t rotationLaunchIdx = 0;
            for(int problemIdx : problemIdxs)
            {
                // Declared first => destroyed last: problem_total covers the whole body,
                // problem_teardown covers destruction of the body's locals (see mark() below).
                ScopedTimer          problemTotalTimer("problem_total");
                ScopeTeardownTimer   problemTeardownTimer("problem_teardown");
                auto problem = problems[problemIdx].get();
                active.assign(devices.begin(),
                              devices.begin()
                                  + (problemFactory.numSlices() > 1 ? devices.size()
                                                                    : problem->world()));

                {
                    ScopedTimer timer("problem_report_index");
                    reporters->report(ResultKey::ProblemIndex, problemIdx);
                    reporters->report(ResultKey::ProblemProgress,
                                      concatenate(problemIdx, "/", lastProblemIdx));
                }

                {
                    ScopedTimer timer("pre_problem");
                    listeners.preProblem(problem);
                }
                {
                    ScopedTimer timer("gpu_input_preparation");
                    forEachDeviceIndexed(active, [&](DeviceContext& ctx, size_t d) {
                        ctx.inputs = ctx.dataInit->prepareGPUInputs(
                            problemFactory.sliceProblem(problem, d));
                    });
                }

                size_t warmupInvocations    = listeners.numWarmupRuns();
                size_t syncs                = listeners.numSyncs();
                size_t enq                  = listeners.numEnqueuesPerSync();
                size_t maxRotatingBufferNum
                    = fusedRotatingSlots(*problem, warmupInvocations, kProfilerRuns, syncs, enq);

                {
                    // Nothing may still be writing into the previous problem's outputs.
                    forEachDevice(devices,
                                  [](DeviceContext&) { static_cast<void>(hipDeviceSynchronize()); });
                    fullOutputs.clear();
                    fullBatchD.clear();
                }

                {
                    ScopedTimer timer("rotating_buffer_preparation");
                    forEachDeviceIndexed(active, [&](DeviceContext& ctx, size_t d) {
                        ctx.inputArr = ctx.dataInit->prepareRotatingGPUOutput(
                            maxRotatingBufferNum,
                            problemFactory.sliceProblem(problem, d),
                            ctx.inputs,
                            ctx.stream);
                        static_cast<void>(hipDeviceSynchronize());
                    });
                    attachFullOutput(problem, 0, device0->inputArr.size());
                }

                // I-cache rotation auto-load: when --icache-rotate-copies=-1,
                // pick the larger of two extra-copy counts:
                //   1) inputArr.size() - 1
                //      Aligns the code rotation cycle with DataInit's actual
                //      data buffer rotation cycle (inputArr.size() = 1 original
                //      + rotatingNum extras).
                //   2) Cache-overflow term targeting ~128KB of L1 I-cache.
                //      On Linux: parse each .co's ELF symbol table to find the
                //      smallest kernel hot-path size K (kernel_start ->
                //      label_GW_End), then load (128KB / K) - 1 extras so the
                //      total rotated code (~128KB) overflows typical L1 I-cache.
                //      On non-Linux: <elf.h> is unavailable; fall back to
                //      args["icache-rotate-size"] as the raw extras count.
                // Use adapter.numRotationModules()==1 as the "not yet loaded"
                // guard so the load only fires on the first problem; subsequent
                // problems reuse the same N.
                {
                    int icacheArg = args["icache-rotate-copies"].as<int>();
                    if(icacheArg == -1 && device0->adapter->numRotationModules() == 1)
                    {
                        auto const& filenames
                            = args["code-object"].as<std::vector<std::string>>();

                        // Term 1: align with data rotation cycle.
                        int extrasFromDataInit = static_cast<int>(device0->inputArr.size()) - 1;

                        // Term 2: cache-overflow term.
#if defined(__linux__)
                        // K = min(kernel_start -> label_GW_End) across all .co.
                        std::uintmax_t K = 0;
                        for(auto const& filename : filenames)
                        {
                            std::uintmax_t sz = getMinKernelSizeToGwEnd(filename);
                            if(sz > 0 && (K == 0 || sz < K))
                                K = sz;
                        }
                        // kCacheBudgetBytes = icache-rotate-size * 2 * 1024.
                        // Default icache-rotate-size=64 -> 128 KB
                        // Loosely targets ~2x typical L1 I-cache.
                        int rotateSizeKB = args["icache-rotate-size"].as<int>();
                        if(rotateSizeKB < 0)
                            rotateSizeKB = 0;
                        std::uintmax_t kCacheBudgetBytes = std::uintmax_t(rotateSizeKB) * 2 * 1024;
                        int extrasFromCache = 0;
                        if(K == 0)
                        {
                            std::cerr << "[icache-rotate] warning: no label_GW_End "
                                    << "found in any --code-object; cache-based "
                                    << "term contributes 0" << std::endl;
                        }
                        else if(kCacheBudgetBytes > K)
                        {
                            extrasFromCache = static_cast<int>(kCacheBudgetBytes / K - 1);
                        }
#else
                        // <elf.h> unavailable on this platform; use the raw
                        // --icache-rotate-size value as the extras count.
                        int extrasFromCache
                            = static_cast<int>(args["icache-rotate-size"].as<int>());
#endif

                        int extras = std::max(extrasFromDataInit, extrasFromCache);
                        if(extras > 0)
                        {
                            ScopedTimer timer("icache_rotate_extra_copies_loading");
                            forEachDevice(devices, [&](DeviceContext& ctx) {
                                for(auto const& filename : filenames)
                                    HIP_CHECK_EXC(ctx.adapter->loadCodeObjectFileExtraCopies(
                                        filename, extras));
                                // Mirror the helper bundle (Kernels.so) into every
                                // rotation slot so helper kernels (PostGSU / betaOnly /
                                // reduction / conversion) resolve under rotation instead
                                // of only from copy 0. The helper is already loaded into
                                // m_modules by initializeLazyLoading at this point.
                                HIP_CHECK_EXC(ctx.adapter->loadHelperKernelExtraCopies(extras));
                            });
                        }
#if defined(__linux__)
                        std::cout << "[icache-rotate] auto extras = max("
                                  << extrasFromDataInit << " from inputArr.size()-1, "
                                  << extrasFromCache << " from "
                                  << kCacheBudgetBytes << "/" << K << ") = "
                                  << extras
                                  << " (total = " << (extras + 1) << " modules)"
                                  << std::endl;
#else
                        std::cout << "[icache-rotate] auto extras = max("
                                  << extrasFromDataInit << " from inputArr.size()-1, "
                                  << extrasFromCache << " from --icache-rotate-size) = "
                                  << extras
                                  << " (total = " << (extras + 1) << " modules)"
                                  << std::endl;
#endif
                    }
                }

                // The first per-solution iteration must re-upload inputs so that
                // the upload happens after preSolution() and can read the picked
                // solution's problemType.mxScaleFormat to pick the correct host
                // upload layout for MX scale tensors. The extra upload is a no-op
                // cost on non-MX problems.
                bool resetInput = true;
                while(solutionIterator->moreSolutionsInProblem())
                {
                    ScopedTimer        solutionTotalTimer("solution_total");
                    ScopeTeardownTimer solutionTeardownTimer("solution_teardown");
                    std::shared_ptr<ContractionSolution> solution;
                    {
                        ScopedTimer timer("solution_selection");
                        solution = solutionIterator->getSolution();
                    }
                    if(solution == nullptr)
                        throw std::runtime_error("Could not find a solution");

                    // WorkgroupMappingXCCCheck admits CU-fallback solutions on the basis that
                    // they launch at WGMXCC=1, as hipBLASLt does; zero keeps the solution's own
                    // mapping.
                    if(auto gemm = dynamic_cast<ContractionProblemGemm*>(problem);
                       gemm && !fusedA2A)
                        gemm->setParams().setWGMXCC(solution->isFallbackForHW(*hardware) ? 1 : 0);

                    {
                        ScopedTimer timer("pre_solution");
                        listeners.preSolution(solution.get());
                    }
                    bool deviceLost = false;
                    bool runThisSolution = false;
                    {
                        ScopedTimer timer("run_current_solution_check");
                        runThisSolution = solutionIterator->runCurrentSolution() && runKernels;
                    }
                    if(runThisSolution)
                    {
                        try
                        {
                            checkFusedA2ASolution(*problem, *solution, *hardware, active.size());
                            checkFusedRotatingSlots(*problem,
                                                    device0->inputArr.size(),
                                                    warmupInvocations,
                                                    kProfilerRuns,
                                                    syncs,
                                                    enq);
                            resetCommBuffers(*problem, active);
                            while(listeners.needMoreRunsInSolution())
                            {
                                ScopedTimer        runIterTotalTimer("run_iteration_total");
                                ScopeTeardownTimer runIterTeardownTimer("run_iteration_teardown");
                                if(resetInput)
                                {
                                    ScopedTimer timer("gpu_input_reset");
                                    struct ResetScope
                                    {
                                        ResetScope() { g_inGpuInputReset = true; }
                                        ~ResetScope() { g_inGpuInputReset = false; }
                                    } resetScope;
                                    forEachDeviceIndexed(
                                        active, [&](DeviceContext& ctx, size_t d) {
                                            ctx.inputArr[0] = ctx.dataInit->prepareGPUInputs(
                                                problemFactory.sliceProblem(problem, d));
                                        });
                                    attachFullOutput(problem, 0, 1);
                                }
                                resetInput = true;
                                synchronizerValidator->beginRunIteration();

                                std::vector<std::vector<std::vector<KernelInvocation>>> kernels;
                                {
                                    ScopedTimer  timer("kernel_solving");
                                    const size_t slots    = device0->inputArr.size();
                                    const size_t channels = fusedA2A ? kCommChannels : 1;
                                    kernels.assign(
                                        std::lcm(slots, channels),
                                        std::vector<std::vector<KernelInvocation>>(active.size()));
                                    for(size_t k = 0; k < kernels.size(); k++)
                                        for(size_t d = 0; d < active.size(); d++)
                                        {
                                            auto&                ctx = *active[d];
                                            ScopedDevice         device(ctx.deviceId);
                                            ContractionInputs    scratch;
                                            ProblemInputs const* inputs = rankInputs(scratch,
                                                                                     *problem,
                                                                                     active,
                                                                                     d,
                                                                                     k);
                                            // --split-devices: the device solves its own slice
                                            ContractionProblem const& deviceProblem
                                                = *problemFactory.sliceProblem(problem, d);
                                            kernels[k][d]
                                                = useUserArgs
                                                      ? solution->solveTensileGPU(deviceProblem,
                                                                                  *inputs,
                                                                                  *hardware,
                                                                                  &dUA,
                                                                                  &dUAHost,
                                                                                  nullptr,
                                                                                  0,
                                                                                  ctx.stream)
                                                      : solution->solve(deviceProblem,
                                                                        *inputs,
                                                                        *hardware,
                                                                        nullptr,
                                                                        0,
                                                                        ctx.stream);
                                        }
                                }

                                auto const   warmupSetupStart  = TimingClock::now();
                                size_t       warmupInvocations = listeners.numWarmupRuns();
                                size_t       warmupEventCount  = kernels[0][0].size();
                                size_t       warmupEventSets = warmupEvents ? warmupInvocations : 0;
                                TimingEvents warmupStartEvents(
                                    active, warmupEventSets, warmupEventCount);
                                TimingEvents warmupStopEvents(
                                    active, warmupEventSets, warmupEventCount);
                                recordTimingSince("warmup_events_setup", warmupSetupStart);

                                // I-cache rotation counter: increments per launchKernels call
                                // and selects which hipModule_t copy services the next launch.
                                // numRotationModules()==1 → no rotation (always copy 0).
                                auto rotateAndSelect = [&]() {
                                    for(auto const& ctx : devices)
                                        ctx->adapter->selectRotationCopy(
                                            (int)(rotationLaunchIdx
                                                  % (size_t)ctx->adapter->numRotationModules()));
                                    rotationLaunchIdx++;
                                };

                                // One counter across warmups, the profiler run and every sync.
                                size_t           launchIdx = 0;
                                GemmRSRecvPoison recvPoison(
                                    *problem,
                                    active,
                                    args["num-elements-to-validate"].as<int>() != 0);
                                auto launchAll = [&](TimingEvents const* startEvents,
                                                     TimingEvents const* stopEvents,
                                                     size_t              invocation) {
                                    const size_t launchNo = launchIdx;
                                    auto const&  launch   = kernels[launchIdx++ % kernels.size()];
                                    for(size_t d = 0; d < active.size(); d++)
                                    {
                                        auto&        ctx = *active[d];
                                        ScopedDevice device(ctx.deviceId);
                                        if(startEvents)
                                            HIP_CHECK_EXC(ctx.adapter->launchKernels(
                                                launch[d],
                                                ctx.stream,
                                                startEvents->card(d)[invocation],
                                                stopEvents->card(d)[invocation]));
                                        else
                                            HIP_CHECK_EXC(ctx.adapter->launchKernels(
                                                launch[d], ctx.stream, nullptr, nullptr));
                                        recvPoison.afterLaunch(d, launchNo);
                                    }
                                    // Join the devices: the next launch starts on every device
                                    // only when this one has finished on all of them, as
                                    // successive launches of an unsplit problem do on one stream.
                                    // Each stream writes its own counter before it waits for the
                                    // others, so no stream can block another. Not one
                                    // hipStreamBatchMemOp: that API is beta, and ROCm 7.2 refuses
                                    // every batch with hipErrorInvalidValue.
                                    if(!joinSplit || active.size() < 2)
                                        return;
                                    ++joinLaunch;
                                    for(size_t d = 0; d < active.size(); d++)
                                    {
                                        auto& stream = active[d]->stream;
                                        HIP_CHECK_EXC(hipStreamWriteValue64(
                                            stream, joinCounters[d].get(), joinLaunch, 0));
                                        for(size_t other = 0; other < active.size(); other++)
                                            if(other != d)
                                                HIP_CHECK_EXC(
                                                    hipStreamWaitValue64(stream,
                                                                         joinCounters[other].get(),
                                                                         joinLaunch,
                                                                         hipStreamWaitValueGte,
                                                                         ~uint64_t(0)));
                                    }
                                };

                                // Whether this run iteration launched anything (for the
                                // end-of-iteration attribution sync below).
                                bool iterationLaunched = false;

                                auto launchWarmup = [&](size_t i) {
                                    if(warmupEvents)
                                        launchAll(&warmupStartEvents, &warmupStopEvents, i);
                                    else
                                        launchAll(nullptr, nullptr, 0);
                                };

                                const size_t firstSyncLaunches
                                    = listeners.numSyncs() > 0 ? listeners.numEnqueuesPerSync() : 0;
                                recvPoison.fillIdle();
                                recvPoison.validateBefore(
                                    launchIdx
                                    + (warmupInvocations > 0 ? 1 : kProfilerRuns + firstSyncLaunches));

                                if(warmupInvocations > 0)
                                {
                                    {
                                        ScopedTimer timer("warmup_runs");
                                        listeners.preWarmup();
                                        launchWarmup(0);
                                        iterationLaunched = true;
                                    }

                                    // Attribution only: wait for warmup 0 under its own timer, so
                                    // the validators' readbacks do not absorb the kernel's runtime.
                                    // Not done without instrumentation, to keep the launch/host
                                    // overlap of production runs.
                                    if(g_timingInstrumentationEnabled)
                                    {
                                        ScopedTimer timer("warmup_first_sync");
                                        forEachDevice(active, [](DeviceContext& ctx) {
                                            HIP_CHECK_EXC(hipStreamSynchronize(ctx.stream));
                                        });
                                    }

                                    {
                                        ScopedTimer timer("validate_warmups");
                                        listeners.validateWarmups(
                                            {0}, warmupStartEvents, warmupStopEvents);
                                    }
                                    recvPoison.fillIdle();
                                    recvPoison.validateBefore(launchIdx + warmupInvocations - 1
                                                              + kProfilerRuns + firstSyncLaunches);

                                    {
                                        ScopedTimer timer("warmup_runs");
                                        for(int i = 1; i < warmupInvocations; i++)
                                            launchWarmup(i);
                                        listeners.postWarmup(warmupStartEvents, warmupStopEvents);
                                    }
                                }

#if TENSILELITE_CLIENT_ENABLE_ROCPROFSDK
                                TimingEvents ProfilerStartEvents(active, 1, warmupEventCount);
                                TimingEvents ProfilerStopEvents(active, 1, warmupEventCount);
                                listeners.preProfiler();
                                rotateAndSelect();
                                launchAll(&ProfilerStartEvents, &ProfilerStopEvents, 0);
                                iterationLaunched = true;
                                listeners.postProfiler();
#endif

                                size_t syncs      = listeners.numSyncs();
                                size_t enq        = listeners.numEnqueuesPerSync();
                                size_t eventCount = gpuTimer ? warmupEventCount : 0;
                                size_t slotCount  = device0->inputArr.size();

                                {
                                    ScopedTimer timer("benchmark_runs");
                                    {
                                        ScopedTimer preSyncsTimer("benchmark_pre_syncs");
                                        listeners.preSyncs();
                                    }
                                    if(enq)
                                        for(int i = 0; i < syncs; i++)
                                        {
                                            if(i > 0)
                                            {
                                                recvPoison.fillIdle();
                                                recvPoison.validateBefore(launchIdx + enq);
                                            }
                                            // Declared first => destroyed last: times the event
                                            // destruction at the end of the iteration (mark() below).
                                            ScopeTeardownTimer eventsTeardownTimer(
                                                "benchmark_events_teardown");
                                            auto const eventsSetupStart = TimingClock::now();
                                            TimingEvents startEvents(active, enq, eventCount);
                                            TimingEvents stopEvents(active, enq, eventCount);
                                            std::vector<size_t> slots;
                                            for(size_t j = 0; j < std::min(enq, slotCount); j++)
                                                slots.push_back((launchIdx + j) % slotCount);
                                            recordTimingSince("benchmark_events_setup",
                                                              eventsSetupStart);

                                            {
                                                ScopedTimer kernelTimer("gpu_kernel_execution");
                                                listeners.preEnqueues();

                                                for(int j = 0; j < enq; j++)
                                                {
                                                    rotateAndSelect();
                                                    launchAll(nullptr, nullptr, 0);
                                                    iterationLaunched = true;

                                                    if(icacheFlush)
                                                    {
                                                        hipLaunchKernelGGL(flush_icache,
                                                                           flushGridSize,
                                                                           64,
                                                                           0,
                                                                           device0->stream);
                                                    }
                                                }

                                                listeners.postEnqueues(startEvents, stopEvents);
                                            }
                                            {
                                                ScopedTimer validateEnqueuesTimer(
                                                    "benchmark_validate_enqueues");
                                                listeners.validateEnqueues(
                                                    slots, startEvents, stopEvents);
                                            }
                                            eventsTeardownTimer.mark();
                                        }

                                    {
                                        ScopedTimer postSyncsTimer("benchmark_post_syncs");
                                        listeners.postSyncs();
                                    }
                                }
                                if(recvPoison.enabled())
                                    std::cout << "GemmRS receive-slot poison: "
                                              << recvPoison.idleFills() << " idle fills, "
                                              << recvPoison.launchFills()
                                              << " fills after a launch" << std::endl;

                                // Attribution only: wait for everything this iteration queued
                                // (e.g. warmups 1..N-1 with SyncsPerBenchmark: 0) under its own
                                // timer. Otherwise the next solution's first blocking call (e.g.
                                // its input reset or GPU readback validation) or an
                                // end-of-iteration check would absorb it. Inside the try: a kernel
                                // fault surfacing here takes the device-lost path below.
                                if(g_timingInstrumentationEnabled && iterationLaunched)
                                {
                                    ScopedTimer timer("run_iteration_sync");
                                    forEachDevice(active, [](DeviceContext& ctx) {
                                        HIP_CHECK_EXC(hipStreamSynchronize(ctx.stream));
                                    });
                                }

                                if(useUserArgs)
                                {
                                    solution->relaseDeviceUserArgs(dUA, dUAHost);
                                }

                                // Check the Synchronizer after all of this iteration's launches,
                                // before the next iteration's input reset (GuardPageAll runs two
                                // iterations). The verdict is reported in postSolution. It can
                                // throw, so it follows the release of the user args.
                                synchronizerValidator->checkRunIteration();
                                runIterTeardownTimer.mark();
                            }
                            forEachDevice(active, [](DeviceContext&) {
                                HIP_CHECK_EXC(hipDeviceSynchronize());
                            });
                        }
                        catch(std::runtime_error const& err)
                        {
                            reporters->report(ResultKey::Validation, "INVALID");
                            reporters->log(LogLevel::Error,
                                           concatenate("Exception occurred: ", err.what(), "\n"));
                            // A sticky error (e.g. a kernel memory fault) leaves the device unusable.
                            for(auto const& ctx : devices)
                            {
                                hipError_t syncErr = hipSetDevice(ctx->deviceId);
                                if(syncErr == hipSuccess)
                                    syncErr = hipDeviceSynchronize();
                                if(syncErr != hipSuccess)
                                {
                                    deviceLost = true;
                                    reporters->log(LogLevel::Error,
                                                   concatenate("Device unusable (",
                                                               hipGetErrorName(syncErr),
                                                               "), aborting.\n"));
                                }
                            }
                            static_cast<void>(hipSetDevice(device0->deviceId));
                        }
                    }

                    {
                        ScopedTimer timer("post_solution");
                        listeners.postSolution();
                    }
                    solutionTeardownTimer.mark();

                    if(deviceLost || (exitOnError && listeners.error() > 0))
                    {
                        flushTimingBuffer();
                        // error range in shell is [0-255]
                        return std::clamp(listeners.error(), 1, 255);
                    }
                }

                {
                    ScopedTimer timer("post_problem");
                    listeners.postProblem();
                }
                problemTeardownTimer.mark();
            }
        }

        listeners.postBenchmarkRun();
    }

    {
        ScopedTimer timer("finalize_report");
        listeners.finalizeReport();
    }

    // Flush all buffered timing records to stderr.
    // Timed with raw chrono instead of ScopedTimer because ScopedTimer pushes
    // its record into the buffer on destruction — after flushTimingBuffer()
    // has already drained and cleared it, so the record would be lost.
    {
        auto flushStart = TimingClock::now();
        recordTimingSince("main_total", mainStart);
        flushTimingBuffer();
        auto flushMs = std::chrono::duration<double, std::milli>(
            TimingClock::now() - flushStart).count();
        std::clog << "TIMING:flush_timing_buffer:" << flushMs << "\n";
        if(g_timingInstrumentationEnabled)
        {
            // Wall-clock stamps so the Python side can split process startup / teardown.
            auto toNs = [](std::chrono::system_clock::time_point t) {
                return std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch())
                    .count();
            };
            std::clog << "TIMING_TS:main_start:" << toNs(mainStartWall) << "\n"
                      << "TIMING_TS:main_end:" << toNs(std::chrono::system_clock::now()) << "\n";
            std::clog.flush();
        }
    }

    // error range in shell is [0-255]
    return std::min(listeners.error(), 255);
}
