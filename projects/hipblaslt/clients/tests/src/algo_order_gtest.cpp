// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// getAllAlgos() must list algorithms in solution-index order. For sizes the
// logic files do not cover, hipblasLtMatmulAlgoGetHeuristic returns the first
// supported entry of that same list, so an order that followed heap addresses
// let identical processes -- e.g. the ranks of a data-parallel job -- run
// numerically different kernels for the same GEMM (ROCM-29721).
//
// The suite name carries the "pre_checkin" token so the ctest presets in
// clients/tests/test_categories.yaml select it.

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <hipblaslt/hipblaslt.h>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace
{
    struct GemmTypes
    {
        hipDataType          ab;
        hipDataType          cd;
        hipblasComputeType_t compute;
    };

    TEST(AlgoOrder_pre_checkin, GetAllAlgosIsSortedBySolutionIndex)
    {
        int deviceCount = 0;
        if(hipGetDeviceCount(&deviceCount) != hipSuccess || deviceCount == 0)
            GTEST_SKIP() << "No GPU available";

        hipblasLtHandle_t handle;
        ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);

        const hipblasOperation_t ops[]   = {HIPBLAS_OP_N, HIPBLAS_OP_T};
        const GemmTypes          types[] = {{HIP_R_32F, HIP_R_32F, HIPBLAS_COMPUTE_32F},
                                            {HIP_R_16F, HIP_R_16F, HIPBLAS_COMPUTE_32F},
                                            {HIP_R_16BF, HIP_R_16BF, HIPBLAS_COMPUTE_32F}};

        size_t checked = 0;
        for(auto opA : ops)
            for(auto opB : ops)
                for(const auto& t : types)
                {
                    std::vector<hipblasLtMatmulHeuristicResult_t> algos;
                    if(hipblaslt_ext::getAllAlgos(handle,
                                                  hipblaslt_ext::GemmType::HIPBLASLT_GEMM,
                                                  opA,
                                                  opB,
                                                  t.ab,
                                                  t.ab,
                                                  t.cd,
                                                  t.cd,
                                                  t.compute,
                                                  algos)
                       != HIPBLAS_STATUS_SUCCESS)
                        continue;

                    std::vector<int> indices;
                    indices.reserve(algos.size());
                    for(auto& result : algos)
                        indices.push_back(hipblaslt_ext::getIndexFromAlgo(result.algo));

                    const auto unordered = std::adjacent_find(
                        indices.begin(), indices.end(), std::greater_equal<int>());
                    EXPECT_TRUE(unordered == indices.end())
                        << "opA=" << opA << " opB=" << opB << " abType=" << t.ab
                        << ": solution index " << *unordered << " at position "
                        << (unordered - indices.begin()) << " is not below the next one";
                    checked += indices.size();
                }

        hipblasLtDestroy(handle);

        if(checked == 0)
            GTEST_SKIP() << "No algorithms available on this device";
    }

    TEST(MultiArchitecture_pre_checkin, LoadsTheGfx1100LibraryAfterAnotherArchitecture)
    {
        int deviceCount = 0;
        if(hipGetDeviceCount(&deviceCount) != hipSuccess || deviceCount < 2)
            GTEST_SKIP() << "At least two HIP devices are required";

        int gfx1100Device = -1;
        int otherDevice   = -1;
        for(int device = 0; device < deviceCount; ++device)
        {
            hipDeviceProp_t properties{};
            ASSERT_EQ(hipGetDeviceProperties(&properties, device), hipSuccess);
            std::string arch(properties.gcnArchName);
            arch = arch.substr(0, arch.find(':'));
            if(arch == "gfx1100")
                gfx1100Device = device;
            else if(otherDevice == -1)
                otherDevice = device;
        }
        if(gfx1100Device == -1 || otherDevice == -1)
            GTEST_SKIP() << "Requires gfx1100 and a device of another architecture";

        int originalDevice = 0;
        ASSERT_EQ(hipGetDevice(&originalDevice), hipSuccess);
        struct DeviceRestore
        {
            int device;
            ~DeviceRestore()
            {
                static_cast<void>(hipSetDevice(device));
            }
        } restore{originalDevice};

        auto hasHeuristic = [](int device, hipDataType inputType) {
            if(hipSetDevice(device) != hipSuccess)
                return false;

            struct Resources
            {
                hipblasLtHandle_t           handle = nullptr;
                hipblasLtMatmulDesc_t       desc   = nullptr;
                hipblasLtMatrixLayout_t     a = nullptr, b = nullptr, c = nullptr;
                hipblasLtMatmulPreference_t pref = nullptr;
                ~Resources()
                {
                    if(pref)
                        hipblasLtMatmulPreferenceDestroy(pref);
                    if(c)
                        hipblasLtMatrixLayoutDestroy(c);
                    if(b)
                        hipblasLtMatrixLayoutDestroy(b);
                    if(a)
                        hipblasLtMatrixLayoutDestroy(a);
                    if(desc)
                        hipblasLtMatmulDescDestroy(desc);
                    if(handle)
                        hipblasLtDestroy(handle);
                }
            } resources;

            if(hipblasLtCreate(&resources.handle) != HIPBLAS_STATUS_SUCCESS
               || hipblasLtMatmulDescCreate(&resources.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F)
                      != HIPBLAS_STATUS_SUCCESS
               || hipblasLtMatrixLayoutCreate(&resources.a, inputType, 64, 64, 64)
                      != HIPBLAS_STATUS_SUCCESS
               || hipblasLtMatrixLayoutCreate(&resources.b, inputType, 64, 64, 64)
                      != HIPBLAS_STATUS_SUCCESS
               || hipblasLtMatrixLayoutCreate(&resources.c, HIP_R_32F, 64, 64, 64)
                      != HIPBLAS_STATUS_SUCCESS
               || hipblasLtMatmulPreferenceCreate(&resources.pref) != HIPBLAS_STATUS_SUCCESS)
                return false;

            const hipblasOperation_t transA = HIPBLAS_OP_T;
            const hipblasOperation_t transB = HIPBLAS_OP_N;
            if(hipblasLtMatmulDescSetAttribute(
                   resources.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA))
                   != HIPBLAS_STATUS_SUCCESS
               || hipblasLtMatmulDescSetAttribute(
                      resources.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB))
                      != HIPBLAS_STATUS_SUCCESS)
                return false;

            uint64_t workspaceSize = 128 * 1024 * 1024;
            if(hipblasLtMatmulPreferenceSetAttribute(resources.pref,
                                                     HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                     &workspaceSize,
                                                     sizeof(workspaceSize))
               != HIPBLAS_STATUS_SUCCESS)
                return false;

            hipblasLtMatmulHeuristicResult_t result{};
            int                              returned = 0;
            return hipblasLtMatmulAlgoGetHeuristic(resources.handle,
                                                   resources.desc,
                                                   resources.a,
                                                   resources.b,
                                                   resources.c,
                                                   resources.c,
                                                   resources.pref,
                                                   1,
                                                   &result,
                                                   &returned)
                       == HIPBLAS_STATUS_SUCCESS
                   && returned > 0;
        };

        EXPECT_TRUE(hasHeuristic(otherDevice, HIP_R_32F))
            << "Failed to initialize the other architecture's Tensile library";
        EXPECT_TRUE(hasHeuristic(gfx1100Device, HIP_R_16BF))
            << "No bf16 GEMM heuristic was returned for gfx1100";
    }
} // namespace
