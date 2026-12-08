// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// getUidFromAlgo reports 0 for an algo whose index is not a shipped TensileLite
// solution: a negative index, an index the library does not have, and the JIT and
// local-kernel ranges, which are not in the UID map. That the UID of a shipped
// solution is the one TensileCreateLibrary stored is checked against the installed
// UID map by SolutionUidMapping_pre_checkin.GetUidFromAlgoMapsBackToItsIndex in
// row_uniformity_gtest.cpp. That a registered local kernel reports 0 is checked in
// local_kernel_register_test.cpp.
//
// The suite name carries the "pre_checkin" token so the ctest presets in
// clients/tests/test_categories.yaml select it.

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <hipblaslt/hipblaslt.h>

#include <Tensile/LocalKernelIndex.hpp>

#include <cstdint>
#include <cstring>
#include <initializer_list>

namespace
{
    bool gpuAvailable()
    {
        int deviceCount = 0;
        return hipGetDeviceCount(&deviceCount) == hipSuccess && deviceCount > 0;
    }

    // An algo as a caller holding an opaque one could build it: only the index is read.
    hipblasLtMatmulAlgo_t algoWithIndex(int index)
    {
        hipblasLtMatmulAlgo_t algo{};
        std::memcpy(algo.data, &index, sizeof(index));
        return algo;
    }

    // getUidFromAlgo is 0 for each index; skips without a GPU.
    void expectZeroUidForIndices(std::initializer_list<int> indices)
    {
        if(!gpuAvailable())
            GTEST_SKIP() << "No GPU available";

        hipblasLtHandle_t handle;
        ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);

        for(int index : indices)
        {
            hipblasLtMatmulAlgo_t algo = algoWithIndex(index);
            ASSERT_EQ(hipblaslt_ext::getIndexFromAlgo(algo), index);
            EXPECT_EQ(hipblaslt_ext::getUidFromAlgo(handle, algo), 0u) << "index " << index;
        }

        hipblasLtDestroy(handle);
    }

    // Not a TensileLite solution, so there is no UID to report.
    TEST(SolutionUid_pre_checkin, GetUidFromAlgoIsZeroForANegativeIndex)
    {
        expectZeroUidForIndices({-1});
    }

    // A caller holding an opaque algo can pass an index the library does not
    // have. The largest index below the JIT range is never shipped.
    TEST(SolutionUid_pre_checkin, GetUidFromAlgoIsZeroForAnUnknownIndex)
    {
        expectZeroUidForIndices({TensileLite::JitKernelIndexBase - 1});
    }

    // JIT kernels and registered local kernels are not in the UID map.
    TEST(SolutionUid_pre_checkin, GetUidFromAlgoIsZeroForJitAndLocalIndices)
    {
        expectZeroUidForIndices(
            {TensileLite::JitKernelIndexBase, TensileLite::LocalKernelIndexBase});
    }
} // namespace
