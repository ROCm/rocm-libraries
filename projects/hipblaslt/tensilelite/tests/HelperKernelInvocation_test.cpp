// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <cstring>
#include <new>
#include <tuple>
#include <utility>

#include <Tensile/ContractionSolution.hpp>
#include <Tensile/hip/HipHardware.hpp>
#include <gtest/gtest.h>

using namespace TensileLite;

namespace
{
    ContractionProblemGemm helperProblem()
    {
        auto problem = ContractionProblemGemm::GEMM(
            false, false, 256, 256, 256, 256, 256, 256, 1.0, false, 1);
        problem.setComputeInputTypeA(rocisa::DataType::Float);
        problem.setComputeInputTypeB(rocisa::DataType::Float);
        problem.setAlphaType(rocisa::DataType::Float);
        problem.setBetaType(rocisa::DataType::Float);
        return problem;
    }
}

// Every helper kernel a solution launches is marked as one, so the adapter
// looks it up in the helper code object instead of the solution's, which does
// not have it.
TEST(HelperKernelInvocation, BuildersMarkTheirKernelsAsHelpers)
{
    ContractionSolution solution;
    solution.sizeMapping.macroTile   = TensileLite::dim3(128, 128, 1);
    solution.sizeMapping.depthU      = 64;
    auto                     problem = helperProblem();
    ContractionInputs        inputs;
    ContractionGroupedInputs grouped;
    grouped.grouped.push_back(inputs);
    hip::HipAMDGPU  device;
    KernelArguments hostArgs(false);

    const std::pair<char const*, KernelInvocation> kernels[] = {
        {"beta-only", solution.generateBetaOnlyCall<false>(problem, inputs)},
        {"output conversion",
         solution.generateOutputConversionCall<false>(problem, inputs, {}, 1, 0, &device)},
        {"grouped output conversion",
         solution.generateOutputConversionCallGroupedGemm<false>(
             {problem}, grouped, device, hostArgs)},
        {"grouped output conversion from user arguments",
         solution.updateUserArgsOutputConversionCallGroupedGemm<false>(
             {problem}, nullptr, nullptr, device)},
        {"reduction", solution.generateReductionCall<false>(problem, inputs)},
    };
    for(auto const& [name, kernel] : kernels)
        EXPECT_TRUE(kernel.isHelperKernel) << name;
}

// The grouped output conversion for user arguments launches in one dimension.
// The invocation is built over storage filled with ones bits, which a launch
// size the builder left unset would keep.
TEST(HelperKernelInvocation, UserArgsConversionLaunchesInOneDimension)
{
    ContractionSolution solution;
    auto                problem = helperProblem();
    hip::HipAMDGPU      device;

    alignas(KernelInvocation) unsigned char storage[sizeof(KernelInvocation)];
    std::memset(storage, 0xff, sizeof(storage));
    auto* kernel = new(storage)
        KernelInvocation(solution.updateUserArgsOutputConversionCallGroupedGemm<false>(
            {problem}, nullptr, nullptr, device));
    EXPECT_EQ(kernel->numWorkGroups.y, 1u);
    EXPECT_EQ(kernel->numWorkGroups.z, 1u);
    EXPECT_EQ(kernel->numWorkItems.y, 1u);
    EXPECT_EQ(kernel->numWorkItems.z, 1u);
    kernel->~KernelInvocation();
}

// The assembly PostGSU16 and larger kernels (gsu > 8, globalSplitUPGR 64) run in smaller
// workgroups when 256-thread ones would leave CUs without one, halving down to 64 until
// every CU gets one. The HIP kernels (globalSplitUPGR 16), fewer slices and launches that
// already fill the CUs keep 256.
TEST(HelperKernelInvocation, PostGsuWorkGroupSizeFollowsTheCUs)
{
    ContractionSolution solution;
    AMDGPU              gfx1250(AMDGPU::Processor::gfx1250, 256, "gfx1250");
    auto                wgSize = [&](size_t m, size_t n, int16_t gsu, size_t pgr) {
        solution.sizeMapping.globalSplitUPGR = pgr;
        auto problem
            = ContractionProblemGemm::GEMM(false, false, m, n, 256, m, 256, m, 1.0, false, 1);
        problem.setComputeInputTypeA(rocisa::DataType::Float);
        problem.setComputeInputTypeB(rocisa::DataType::Float);
        problem.setAlphaType(rocisa::DataType::Float);
        problem.setBetaType(rocisa::DataType::Float);
        problem.setParams().setGSU(gsu);
        ContractionInputs inputs;
        return solution.generateOutputConversionCall<false>(problem, inputs, {}, 1, 0, &gfx1250)
            .workGroupSize.x;
    };
    EXPECT_EQ(wgSize(48, 80, 64, 64), 64u); // 960 threads (VW4): 4 workgroups of 256
    EXPECT_EQ(wgSize(256, 640, 64, 64), 128u); // 40960 threads: 160 of 256, 320 of 128
    EXPECT_EQ(wgSize(1024, 1024, 64, 64), 256u); // 1024 workgroups of 256
    EXPECT_EQ(wgSize(48, 80, 8, 64), 256u); // PostGSU8
    EXPECT_EQ(wgSize(48, 80, 64, 16), 256u); // HIP PostGSU kernels
}

// The assembly PostGSU kernels (globalSplitUPGR 64) take the workgroup size in batchMode
// [31:16]: theirs may lie past the preloaded kernel arguments. The HIP kernels
// (globalSplitUPGR 16) get the batch mode alone.
TEST(HelperKernelInvocation, AssemblyPostGsuKernelsTakeTheWorkGroupSizeInBatchMode)
{
    ContractionSolution solution;
    AMDGPU              gfx1250(AMDGPU::Processor::gfx1250, 256, "gfx1250");
    auto                launch = [&](size_t m, size_t n, int16_t gsu, size_t pgr) {
        solution.sizeMapping.globalSplitUPGR = pgr;
        auto problem
            = ContractionProblemGemm::GEMM(false, false, m, n, 256, m, 256, m, 1.0, false, 1);
        problem.setComputeInputTypeA(rocisa::DataType::Float);
        problem.setComputeInputTypeB(rocisa::DataType::Float);
        problem.setAlphaType(rocisa::DataType::Float);
        problem.setBetaType(rocisa::DataType::Float);
        problem.setParams().setGSU(gsu);
        ContractionInputs inputs;
        auto              kernel
            = solution.generateOutputConversionCall<true>(problem, inputs, {}, 1, 0, &gfx1250);
        uint32_t batchMode = KernelArguments::const_iterator(kernel.args, "batchMode");
        return std::make_pair(batchMode, kernel.workGroupSize.x);
    };
    for(auto [m, n, gsu] : {std::tuple<size_t, size_t, int16_t>{48, 80, 64},
                            {256, 640, 64},
                            {1024, 1024, 64},
                            {48, 80, 8}})
    {
        auto [batchMode, wgSize] = launch(m, n, gsu, 64);
        EXPECT_EQ(batchMode, wgSize << 16) << m << "x" << n << " gsu " << gsu;
        EXPECT_EQ(launch(m, n, gsu, 16).first, 0u) << m << "x" << n << " gsu " << gsu;
    }
}

// A SingleBuffer solution launches PostGSU1 whatever its gsu, a HIP kernel for every
// solution: it gets the batch mode alone, which it compares with 0 for a strided batch,
// and 256-thread workgroups, even with a globalSplitUPGR of the assembly kernels.
TEST(HelperKernelInvocation, SingleBufferPostGsuKernelGetsTheBatchModeAlone)
{
    ContractionSolution solution;
    solution.sizeMapping.globalSplitUPGR    = 64;
    solution.sizeMapping.globalAccumulation = 1;
    AMDGPU gfx1250(AMDGPU::Processor::gfx1250, 256, "gfx1250");
    for(int16_t gsu : {4, 64})
    {
        auto problem
            = ContractionProblemGemm::GEMM(false, false, 48, 80, 256, 48, 256, 48, 1.0, false, 1);
        problem.setComputeInputTypeA(rocisa::DataType::Float);
        problem.setComputeInputTypeB(rocisa::DataType::Float);
        problem.setAlphaType(rocisa::DataType::Float);
        problem.setBetaType(rocisa::DataType::Float);
        problem.setParams().setGSU(gsu);
        ContractionInputs inputs;
        auto              kernel
            = solution.generateOutputConversionCall<true>(problem, inputs, {}, 1, 1, &gfx1250);
        EXPECT_NE(kernel.kernelName.find("_PostGSU1_"), std::string::npos) << kernel.kernelName;
        EXPECT_EQ(uint32_t(KernelArguments::const_iterator(kernel.args, "batchMode")), 0u)
            << "gsu " << gsu;
        EXPECT_EQ(kernel.workGroupSize.x, 256u) << "gsu " << gsu;
    }
}
