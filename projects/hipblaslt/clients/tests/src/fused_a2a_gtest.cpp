// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Tests of GEMM_A2A beyond its documented promises, which are contract tests in
// experimental/contract_gemm_a2a_gtest.cpp: rocRoller, getAllAlgos, grouped GEMM, the extension
// API, and the current kernels' limits.
//
// Suite names must keep their "pre_checkin" or "multi_gpu" token. The ctest presets in
// clients/tests/test_categories.yaml select by loose substring on that token, so a suite without
// one is invisible to them.

#define ROCM_ENABLE_EXPERIMENTAL_APIS 1
#include "experimental/contract_gemm_a2a_helpers.hpp"
#include "rocblaslt_fused_a2a_peers.hpp"

#ifdef HIPBLASLT_ENABLE_A2A_SDMA_CLIENTS
#include <FusedA2ATopology.hpp>

#include <numeric>
#endif

using namespace gemm_a2a_test;

using FusedA2ADispatch_pre_checkin         = gemm_a2a_test::FusedA2ADispatch;
using FusedA2APrologueDispatch_pre_checkin = gemm_a2a_test::FusedA2APrologueDispatch;

namespace
{
    using MatmulDesc = std::unique_ptr<std::remove_pointer_t<hipblasLtMatmulDesc_t>,
                                       decltype(&hipblasLtMatmulDescDestroy)>;
    using Layout     = std::unique_ptr<std::remove_pointer_t<hipblasLtMatrixLayout_t>,
                                       decltype(&hipblasLtMatrixLayoutDestroy)>;

    Layout groupedLayout(hipDataType type, uint64_t rows, uint64_t cols)
    {
        hipblasLtMatrixLayout_t layout = nullptr;
        EXPECT_EQ(hipblasLtGroupedMatrixLayoutCreate(&layout, type, 1, nullptr, nullptr, nullptr),
                  HIPBLAS_STATUS_SUCCESS);
        const int64_t ld = int64_t(rows);
        EXPECT_EQ(hipblasLtMatrixLayoutSetAttribute(
                      layout, HIPBLASLT_MATRIX_LAYOUT_ROWS, &rows, sizeof(rows)),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(hipblasLtMatrixLayoutSetAttribute(
                      layout, HIPBLASLT_MATRIX_LAYOUT_COLS, &cols, sizeof(cols)),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(
            hipblasLtMatrixLayoutSetAttribute(layout, HIPBLASLT_MATRIX_LAYOUT_LD, &ld, sizeof(ld)),
            HIPBLAS_STATUS_SUCCESS);
        return Layout(layout, &hipblasLtMatrixLayoutDestroy);
    }

    // On gfx950, a device library built from all the logic files must have both fused kernels.
    bool fusedKernelsRequired()
    {
#ifdef HIPBLASLT_TEST_FULL_DEVICE_LIBRARY
        int             device = 0;
        hipDeviceProp_t props  = {};
        return hipGetDevice(&device) == hipSuccess
               && hipGetDeviceProperties(&props, device) == hipSuccess
               && std::string(props.gcnArchName).rfind("gfx950", 0) == 0;
#else
        return false;
#endif
    }

    TEST_F(FusedA2ADispatch_pre_checkin, Gfx950DeviceLibraryHasTheGemmA2AKernel)
    {
        if(!fusedKernelsRequired())
            GTEST_SKIP() << "needs gfx950 and a device library built from all the logic files";
        transposeA();
        registerOneRank();
        completeAndAttach();
        makeD();

        int returned = 0;
        ASSERT_EQ(heuristic(nullptr, &returned), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(returned, 1) << "no GemmA2A solution for the BF16 TN problem";
    }

    TEST_F(FusedA2ADispatch_pre_checkin, Gfx950DeviceLibraryHasTheGemmA2AKernelForNN)
    {
        if(!fusedKernelsRequired())
            GTEST_SKIP() << "needs gfx950 and a device library built from all the logic files";
        registerOneRank();
        completeAndAttach();
        makeD();

        int returned = 0;
        ASSERT_EQ(heuristic(nullptr, &returned), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(returned, 1) << "no GemmA2A solution for the BF16 NN problem";
    }

    TEST_F(FusedA2ADispatch_pre_checkin, ForcedRocRollerKeepsTheFusedSolution)
    {
        transposeA();
        registerOneRank();
        completeAndAttach();
        makeD();

        hipblasLtMatmulHeuristicResult_t fusedResult = {};
        int                              returned    = 0;
        ASSERT_EQ(heuristic(&fusedResult, &returned), HIPBLAS_STATUS_SUCCESS);
        if(returned == 0)
            GTEST_SKIP() << "no fused BF16 TN solution in the loaded library";

        ASSERT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
        handle                  = nullptr;
        const char*       env   = "HIPBLASLT_USE_ROCROLLER";
        const char*       saved = std::getenv(env);
        const std::string savedValue(saved ? saved : "");
        setenv(env, "1", 1);
        const hipblasStatus_t created = hipblasLtCreate(&handle);
        if(saved)
            setenv(env, savedValue.c_str(), 1);
        else
            unsetenv(env);
        ASSERT_EQ(created, HIPBLAS_STATUS_SUCCESS);
        registerOneRank();

        hipblasLtMatmulHeuristicResult_t forcedResult = {};
        returned                                      = 0;
        ASSERT_EQ(heuristic(&forcedResult, &returned), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(returned, 1);
        EXPECT_EQ(
            memcmp(forcedResult.algo.data, fusedResult.algo.data, sizeof(fusedResult.algo.data)),
            0);
    }

    TEST_F(FusedA2ADispatch_pre_checkin, GetAllAlgosOmitsTheFusedSolution)
    {
        transposeA();
        registerOneRank();
        completeAndAttach();
        makeD();

        hipblasLtMatmulHeuristicResult_t fusedResult = {};
        int                              returned    = 0;
        ASSERT_EQ(heuristic(&fusedResult, &returned), HIPBLAS_STATUS_SUCCESS);
        if(returned == 0)
            GTEST_SKIP() << "no fused BF16 TN solution in the loaded library";
        const int fusedIndex = hipblaslt_ext::getIndexFromAlgo(fusedResult.algo);

        std::vector<hipblasLtMatmulHeuristicResult_t> all;
        ASSERT_EQ(hipblaslt_ext::getAllAlgos(handle,
                                             hipblaslt_ext::GemmType::HIPBLASLT_GEMM,
                                             HIPBLAS_OP_T,
                                             HIPBLAS_OP_N,
                                             HIP_R_16BF,
                                             HIP_R_16BF,
                                             HIP_R_16BF,
                                             HIP_R_16BF,
                                             HIPBLAS_COMPUTE_32F,
                                             all),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_FALSE(all.empty());
        for(hipblasLtMatmulHeuristicResult_t& result : all)
            EXPECT_NE(hipblaslt_ext::getIndexFromAlgo(result.algo), fusedIndex);
    }

    TEST_F(FusedA2ADispatch_pre_checkin, ExtGroupedGemmRejectsAFusedDescriptor)
    {
        transposeA();
        registerOneRank();
        completeAndAttach();
        makeD();

        hipblasLtMatmulDesc_t created = nullptr;
        ASSERT_EQ(hipblasLtMatmulDescCreate(&created, HIPBLAS_COMPUTE_32F, HIP_R_32F),
                  HIPBLAS_STATUS_SUCCESS);
        const MatmulDesc         plainDesc(created, &hipblasLtMatmulDescDestroy);
        const hipblasOperation_t op = HIPBLAS_OP_T;
        EXPECT_EQ(hipblasLtMatmulDescSetAttribute(
                      plainDesc.get(), HIPBLASLT_MATMUL_DESC_TRANSA, &op, sizeof(op)),
                  HIPBLAS_STATUS_SUCCESS);

        DeviceBuffer a(kK * kM * 2), b(kK * kN * 2), d(kLdd * kN * 2);
        ASSERT_TRUE(a.ptr && b.ptr && d.ptr);
        float alpha = 1.f;
        float beta  = 0.f;

        std::vector<hipblasLtMatmulDesc_t>   descs = {plainDesc.get(), matmulDesc};
        std::vector<void*>                   alphas(2, &alpha), betas(2, &beta);
        std::vector<void*>                   as(2, a.ptr), bs(2, b.ptr), ds(2, d.ptr);
        std::vector<hipblasLtMatrixLayout_t> matAs(2, Adesc), matBs(2, Bdesc), matDs(2, Ddesc);

        hipblaslt_ext::GroupedGemm grouped(handle,
                                           HIPBLAS_OP_T,
                                           HIPBLAS_OP_N,
                                           HIP_R_16BF,
                                           HIP_R_16BF,
                                           HIP_R_16BF,
                                           HIP_R_16BF,
                                           HIPBLAS_COMPUTE_32F);
        EXPECT_EQ(
            grouped.setProblem(descs, alphas, as, matAs, bs, matBs, betas, ds, matDs, ds, matDs),
            HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST_F(FusedA2ADispatch_pre_checkin, GroupedHeuristicRejectsAFusedDescriptor)
    {
        constexpr int64_t m = 256, n = 256, k = 256;
        Layout layA = groupedLayout(HIP_R_16BF, m, k), layB = groupedLayout(HIP_R_16BF, k, n),
               layD = groupedLayout(HIP_R_16BF, m, n);
        registerOneRank();
        completeAndAttach(m);

        hipblasLtMatmulHeuristicResult_t result   = {};
        int                              returned = 0;
        EXPECT_EQ(hipblasLtMatmulAlgoGetHeuristic(handle,
                                                  matmulDesc,
                                                  layA.get(),
                                                  layB.get(),
                                                  layD.get(),
                                                  layD.get(),
                                                  pref,
                                                  1,
                                                  &result,
                                                  &returned),
                  HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST_F(FusedA2ADispatch_pre_checkin, GroupedMatmulRejectsAFusedDescriptorAfterAPlainLaunch)
    {
        constexpr int64_t m = 256, n = 256, k = 256, scaleBlock = 32;
        constexpr size_t  workspaceSize = size_t{64} << 20;

        const hipblasOperation_t           opA = HIPBLAS_OP_T;
        const hipblasLtMatmulMatrixScale_t mode
            = HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_32_8_EXT;
        ASSERT_EQ(hipblasLtMatmulDescSetAttribute(
                      matmulDesc, HIPBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA)),
                  HIPBLAS_STATUS_SUCCESS);
        for(auto attr : {HIPBLASLT_MATMUL_DESC_A_SCALE_MODE, HIPBLASLT_MATMUL_DESC_B_SCALE_MODE})
            ASSERT_EQ(hipblasLtMatmulDescSetAttribute(matmulDesc, attr, &mode, sizeof(mode)),
                      HIPBLAS_STATUS_SUCCESS);

        DeviceBuffer a(k * m), b(k * n), d(m * n * 2), scaleA(k / scaleBlock * m),
            scaleB(k / scaleBlock * n), ws(workspaceSize), ptrs(5 * sizeof(void*));
        ASSERT_TRUE(a.ptr && b.ptr && d.ptr && scaleA.ptr && scaleB.ptr && ws.ptr && ptrs.ptr);
        void* hostPtrs[] = {a.ptr, b.ptr, d.ptr, scaleA.ptr, scaleB.ptr};
        ASSERT_EQ(hipMemcpy(ptrs.ptr, hostPtrs, sizeof(hostPtrs), hipMemcpyHostToDevice),
                  hipSuccess);
        void** slots = static_cast<void**>(ptrs.ptr);
        for(auto [attr, slot] : {std::pair{HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER, slots + 3},
                                 std::pair{HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER, slots + 4}})
            ASSERT_EQ(hipblasLtMatmulDescSetAttribute(matmulDesc, attr, &slot, sizeof(slot)),
                      HIPBLAS_STATUS_SUCCESS);

        Layout layA = groupedLayout(HIP_R_8F_E4M3, k, m), layB = groupedLayout(HIP_R_8F_E4M3, k, n),
               layD = groupedLayout(HIP_R_16BF, m, n);

        const uint64_t wsLimit = workspaceSize;
        ASSERT_EQ(hipblasLtMatmulPreferenceSetAttribute(
                      pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsLimit, sizeof(wsLimit)),
                  HIPBLAS_STATUS_SUCCESS);
        hipblasLtMatmulHeuristicResult_t result   = {};
        int                              returned = 0;
        ASSERT_EQ(hipblasLtMatmulAlgoGetHeuristic(handle,
                                                  matmulDesc,
                                                  layA.get(),
                                                  layB.get(),
                                                  layD.get(),
                                                  layD.get(),
                                                  pref,
                                                  1,
                                                  &result,
                                                  &returned),
                  HIPBLAS_STATUS_SUCCESS);
        if(returned == 0)
            GTEST_SKIP() << "no grouped MXFP8 solution in the loaded library";

        const float alpha = 1.f, beta = 0.f;
        auto        matmul = [&] {
            return hipblasLtMatmul(handle,
                                   matmulDesc,
                                   &alpha,
                                   slots,
                                   layA.get(),
                                   slots + 1,
                                   layB.get(),
                                   &beta,
                                   slots + 2,
                                   layD.get(),
                                   slots + 2,
                                   layD.get(),
                                   &result.algo,
                                   ws.ptr,
                                   workspaceSize,
                                   nullptr);
        };
        ASSERT_EQ(matmul(), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

        registerOneRank();
        completeAndAttach(m);
        EXPECT_EQ(matmul(), HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST_F(FusedA2ADispatch_pre_checkin, IsAlgoSupportedRejectsChannelOutsideTheCommunicator)
    {
        transposeA();
        registerOneRank();
        completeAndAttach();
        makeD();

        hipblasLtMatmulHeuristicResult_t fusedResult = {};
        int                              returned    = 0;
        ASSERT_EQ(heuristic(&fusedResult, &returned), HIPBLAS_STATUS_SUCCESS);
        if(returned == 0)
            GTEST_SKIP() << "no fused BF16 TN solution in the loaded library";

        const float alpha     = 1.f;
        const float beta      = 0.f;
        size_t      workspace = 0;
        ASSERT_EQ(hipblaslt_ext::matmulIsAlgoSupported(handle,
                                                       matmulDesc,
                                                       &alpha,
                                                       Adesc,
                                                       Bdesc,
                                                       &beta,
                                                       Ddesc,
                                                       Ddesc,
                                                       fusedResult.algo,
                                                       workspace),
                  HIPBLAS_STATUS_SUCCESS);

        const uint32_t channel = 1;
        ASSERT_EQ(hipblasLtExperimentalFusionSetAttribute(
                      fused, HIPBLASLT_EXPERIMENTAL_FUSION_COMM_CHANNEL, &channel, sizeof(channel)),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(hipblaslt_ext::matmulIsAlgoSupported(handle,
                                                       matmulDesc,
                                                       &alpha,
                                                       Adesc,
                                                       Bdesc,
                                                       &beta,
                                                       Ddesc,
                                                       Ddesc,
                                                       fusedResult.algo,
                                                       workspace),
                  HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST_F(FusedA2ADispatch_pre_checkin, IsAlgoSupportedRejectsPerRankArraysNotOfWorldLength)
    {
        transposeA();
        registerOneRank();
        completeAndAttach();
        makeD();

        hipblasLtMatmulHeuristicResult_t fusedResult = {};
        int                              returned    = 0;
        ASSERT_EQ(heuristic(&fusedResult, &returned), HIPBLAS_STATUS_SUCCESS);
        if(returned == 0)
            GTEST_SKIP() << "no fused BF16 TN solution in the loaded library";

        void* recv[2] = {reinterpret_cast<void*>(0x1000), reinterpret_cast<void*>(0x1100)};
        ASSERT_EQ(hipblasLtExperimentalFusionSetAttribute(
                      fused, HIPBLASLT_EXPERIMENTAL_FUSION_A2A_RECV_PTRS, recv, sizeof(recv)),
                  HIPBLAS_STATUS_SUCCESS);

        const float alpha     = 1.f;
        const float beta      = 0.f;
        size_t      workspace = 0;
        EXPECT_EQ(hipblaslt_ext::matmulIsAlgoSupported(handle,
                                                       matmulDesc,
                                                       &alpha,
                                                       Adesc,
                                                       Bdesc,
                                                       &beta,
                                                       Ddesc,
                                                       Ddesc,
                                                       fusedResult.algo,
                                                       workspace),
                  HIPBLAS_STATUS_INVALID_VALUE);

        int supported = 0;
        EXPECT_NE(hipblaslt_ext::isSolutionSupported(&fusedResult,
                                                     handle,
                                                     matmulDesc,
                                                     &alpha,
                                                     Adesc,
                                                     Bdesc,
                                                     &beta,
                                                     Ddesc,
                                                     Ddesc,
                                                     &workspace,
                                                     &supported),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(supported, 0);
    }

    TEST_F(FusedA2ADispatch_pre_checkin, RejectsBatchedGemm)
    {
        registerOneRank();
        completeAndAttach();
        makeD();

        const int32_t batchCount = 2;
        ASSERT_EQ(hipblasLtMatrixLayoutSetAttribute(Ddesc,
                                                    HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                                                    &batchCount,
                                                    sizeof(batchCount)),
                  HIPBLAS_STATUS_SUCCESS);

        EXPECT_EQ(heuristic(), HIPBLAS_STATUS_INVALID_VALUE);
    }

    // A D type other than BF16 is missing capability, not a bad shape: the
    // element size is a constant in the copy descriptor's field arithmetic, so
    // another type is wrong addresses rather than a slower path.
    TEST_F(FusedA2ADispatch_pre_checkin, ReportsMissingCapabilityForNonBf16D)
    {
        registerOneRank();
        completeAndAttach();
        makeD(HIP_R_32F);
        EXPECT_EQ(heuristic(), HIPBLAS_STATUS_NOT_SUPPORTED);
    }

    TEST_F(FusedA2ADispatch_pre_checkin, RejectsShardExtentThatIsNotA16ByteMultiple)
    {
        registerOneRank();
        completeAndAttach(4);
        makeD();
        EXPECT_EQ(heuristic(), HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST_F(FusedA2ADispatch_pre_checkin, RejectsLddThatIsNotA16ByteMultiple)
    {
        registerOneRank();
        completeAndAttach();
        makeD(HIP_R_16BF, kM, kLdd + 1);
        EXPECT_EQ(heuristic(), HIPBLAS_STATUS_INVALID_VALUE);
    }

    // The copy descriptor's extent field is 14 bits wide, counted in its 16-byte
    // addressing granularity.
    TEST_F(FusedA2ADispatch_pre_checkin, RejectsShardExtentBeyondTheCopyDescriptor)
    {
        constexpr int64_t kWideM = 8 * 16384;
        registerOneRank();
        completeAndAttach(kWideM);
        makeD(HIP_R_16BF, kWideM, kWideM);
        EXPECT_EQ(heuristic(), HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST_F(FusedA2APrologueDispatch_pre_checkin, Gfx950DeviceLibraryHasTheA2AGemmKernel)
    {
        if(!fusedKernelsRequired())
            GTEST_SKIP() << "needs gfx950 and a device library built from all the logic files";
        registerOneRank();
        completeAndAttach();

        hipblasLtMatmulAlgo_t algo;
        EXPECT_TRUE(firstAlgo(algo)) << "no A2AGemm solution for the BF16 TN problem";
    }

    TEST_F(FusedA2APrologueDispatch_pre_checkin, Gfx950DeviceLibraryHasTheA2AGemmKernelForNN)
    {
        if(!fusedKernelsRequired())
            GTEST_SKIP() << "needs gfx950 and a device library built from all the logic files";
        const hipblasOperation_t opA = HIPBLAS_OP_N;
        ASSERT_EQ(hipblasLtMatmulDescSetAttribute(
                      matmulDesc, HIPBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA)),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutDestroy(Adesc), HIPBLAS_STATUS_SUCCESS);
        Adesc = nullptr;
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&Adesc, HIP_R_16BF, kM, kK, kM),
                  HIPBLAS_STATUS_SUCCESS);
        registerOneRank();
        completeAndAttach();

        hipblasLtMatmulAlgo_t algo;
        EXPECT_TRUE(firstAlgo(algo)) << "no A2AGemm solution for the BF16 NN problem";
    }

    TEST_F(FusedA2APrologueDispatch_pre_checkin, IsAlgoSupportedRejectsQueuesThatDoNotMatchWorld)
    {
        registerOneRank();
        completeAndAttach();
        hipblasLtMatmulAlgo_t algo;
        if(!firstAlgo(algo))
            GTEST_SKIP() << "no A2AGemm solution in the loaded library";
        ASSERT_EQ(isAlgoSupported(algo), HIPBLAS_STATUS_SUCCESS);

        ASSERT_EQ(setQueues({fakeQueue(0x2000), fakeQueue(0x3000)}), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(isAlgoSupported(algo), HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST_F(FusedA2APrologueDispatch_pre_checkin, IsAlgoSupportedRejectsMissingQueues)
    {
        registerOneRank();
        completeAndAttach();
        hipblasLtMatmulAlgo_t algo;
        if(!firstAlgo(algo))
            GTEST_SKIP() << "no A2AGemm solution in the loaded library";

        hipblasLtExperimentalFusionDescriptor_t noQueues = nullptr;
        ASSERT_EQ(hipblasLtExperimentalFusionCreate(&noQueues), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtExperimentalFusionAddPrologue(
                      noQueues, HIPBLASLT_EXPERIMENTAL_FUSEABLE_PROLOGUE_A2A_PREFIX),
                  HIPBLAS_STATUS_SUCCESS);
        std::swap(prologue, noQueues);
        ASSERT_EQ(setPeerBPtrs({reinterpret_cast<void*>(0x100000)}), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(setStagingBuffer(reinterpret_cast<void*>(0x200000)), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(attach(HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_PROLOGUE, prologue),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(hipblasLtExperimentalFusionDestroy(noQueues), HIPBLAS_STATUS_SUCCESS);

        EXPECT_EQ(isAlgoSupported(algo), HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST_F(FusedA2APrologueDispatch_pre_checkin, IsAlgoSupportedRejectsBothSidesAttached)
    {
        registerOneRank();
        completeAndAttach();
        hipblasLtMatmulAlgo_t algo;
        if(!firstAlgo(algo))
            GTEST_SKIP() << "no A2AGemm solution in the loaded library";
        ASSERT_EQ(isAlgoSupported(algo), HIPBLAS_STATUS_SUCCESS);

        makeEpilogue();
        ASSERT_EQ(attach(HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_EPILOGUE, epilogue),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(isAlgoSupported(algo), HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST_F(FusedA2APrologueDispatch_pre_checkin, RejectsAnEmptyBound)
    {
        registerOneRank();
        completeAndAttach();
        ASSERT_EQ(hipblasLtMatrixLayoutDestroy(Adesc), HIPBLAS_STATUS_SUCCESS);
        Adesc = nullptr;
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&Adesc, HIP_R_16BF, 0, kM, 1),
                  HIPBLAS_STATUS_SUCCESS);
        makeB(0, kN, 0);
        EXPECT_EQ(heuristic(), HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST_F(FusedA2APrologueDispatch_pre_checkin, RejectsBatchedGemm)
    {
        registerOneRank();
        completeAndAttach();
        const int32_t batchCount = 2;
        for(hipblasLtMatrixLayout_t layout : {Adesc, Bdesc, Ddesc})
            ASSERT_EQ(
                hipblasLtMatrixLayoutSetAttribute(
                    layout, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batchCount, sizeof(batchCount)),
                HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(heuristic(), HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST_F(FusedA2APrologueDispatch_pre_checkin, ReportsMissingCapabilityForNonBf16B)
    {
        registerOneRank();
        completeAndAttach();
        for(hipblasLtMatrixLayout_t* layout : {&Adesc, &Bdesc})
        {
            ASSERT_EQ(hipblasLtMatrixLayoutDestroy(*layout), HIPBLAS_STATUS_SUCCESS);
            *layout = nullptr;
        }
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&Adesc, HIP_R_16F, kK, kM, kK),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&Bdesc, HIP_R_16F, kK, kN, kK),
                  HIPBLAS_STATUS_SUCCESS);
        makeD(HIP_R_16F);
        EXPECT_EQ(heuristic(), HIPBLAS_STATUS_NOT_SUPPORTED);
    }

    TEST_F(FusedA2APrologueDispatch_pre_checkin, RejectsRowBeyondTheCopyDescriptor)
    {
        constexpr int64_t kWideK = 8 * 16384 + 8;
        registerOneRank();
        completeAndAttach();
        ASSERT_EQ(hipblasLtMatrixLayoutDestroy(Adesc), HIPBLAS_STATUS_SUCCESS);
        Adesc = nullptr;
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&Adesc, HIP_R_16BF, kWideK, kM, kWideK),
                  HIPBLAS_STATUS_SUCCESS);
        makeB(kWideK, kN, kWideK);
        EXPECT_EQ(heuristic(), HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST_F(FusedA2APrologueDispatch_pre_checkin, RejectsABlockThatIsNotA128ByteMultiple)
    {
        constexpr int64_t kNarrowK = 8;
        constexpr int64_t kNarrowN = 4;
        registerOneRank();
        completeAndAttach();
        ASSERT_EQ(hipblasLtMatrixLayoutDestroy(Adesc), HIPBLAS_STATUS_SUCCESS);
        Adesc = nullptr;
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&Adesc, HIP_R_16BF, kNarrowK, kM, kNarrowK),
                  HIPBLAS_STATUS_SUCCESS);
        makeB(kNarrowK, kNarrowN, kNarrowK);
        makeD(HIP_R_16BF, kM, kNarrowN);
        EXPECT_EQ(heuristic(), HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST_F(FusedA2APrologueDispatch_pre_checkin, EpilogueShapeRulesDoNotApply)
    {
        registerOneRank();
        completeAndAttach();
        makeD(HIP_R_32F, 64, kN);
        ASSERT_EQ(hipblasLtMatrixLayoutDestroy(Adesc), HIPBLAS_STATUS_SUCCESS);
        Adesc = nullptr;
        ASSERT_EQ(hipblasLtMatrixLayoutCreate(&Adesc, HIP_R_16BF, kK, 64, kK),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(heuristic(), HIPBLAS_STATUS_SUCCESS);
    }

    TEST_F(FusedA2APrologueDispatch_pre_checkin, MatmulRejectsMissingQueues)
    {
        registerOneRank();
        DeviceBuffer a(kK * kM * 2), b(kK * kN * 2), d(kM * kN * 2), gather(kK * kN * 2);
        ASSERT_TRUE(a.ptr && b.ptr && d.ptr && gather.ptr);
        ASSERT_EQ(setPeerBPtrs({b.ptr}), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(setStagingBuffer(gather.ptr), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(attach(HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_PROLOGUE, prologue),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(matmul(a.ptr, b.ptr, d.ptr), HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST_F(FusedA2APrologueDispatch_pre_checkin, GroupedHeuristicRejectsAPrologueDescriptor)
    {
        Layout layA = groupedLayout(HIP_R_16BF, kK, kM), layB = groupedLayout(HIP_R_16BF, kK, kN),
               layD = groupedLayout(HIP_R_16BF, kM, kN);
        registerOneRank();
        completeAndAttach();

        hipblasLtMatmulHeuristicResult_t result   = {};
        int                              returned = 0;
        EXPECT_EQ(hipblasLtMatmulAlgoGetHeuristic(handle,
                                                  matmulDesc,
                                                  layA.get(),
                                                  layB.get(),
                                                  layD.get(),
                                                  layD.get(),
                                                  pref,
                                                  1,
                                                  &result,
                                                  &returned),
                  HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST_F(FusedA2APrologueDispatch_pre_checkin, ExtGemmRejectsAPrologueDescriptor)
    {
        registerOneRank();
        completeAndAttach();

        hipblaslt_ext::Gemm gemm(handle,
                                 HIPBLAS_OP_T,
                                 HIPBLAS_OP_N,
                                 HIP_R_16BF,
                                 HIP_R_16BF,
                                 HIP_R_16BF,
                                 HIP_R_16BF,
                                 HIPBLAS_COMPUTE_32F);
        DeviceBuffer        a(kK * kM * 2), b(kK * kN * 2), d(kM * kN * 2);
        ASSERT_TRUE(a.ptr && b.ptr && d.ptr);
        const float alpha = 1.f;
        const float beta  = 0.f;
        EXPECT_EQ(
            gemm.setProblem(
                matmulDesc, &alpha, a.ptr, Adesc, b.ptr, Bdesc, &beta, d.ptr, Ddesc, d.ptr, Ddesc),
            HIPBLAS_STATUS_INVALID_VALUE);
    }

    /************************************************************************
     * Empty queue entries: the ranks a gfx1250 epilogue writes directly.
     ***********************************************************************/

    TEST(FusedA2AEmptyQueues_pre_checkin, OnlyAnAllNullEntryOutsideTheDirectRanksCounts)
    {
        hipblasLtExperimentalSdmaQueue_t partial = fakeQueue(0x30000);
        partial.queueBuf                         = nullptr;
        const hipblasLtExperimentalSdmaQueue_t queues[3]
            = {fakeQueue(0x10000), partial, hipblasLtExperimentalSdmaQueue_t{}};
        const bool directLast[3]   = {false, false, true};
        const bool directMiddle[3] = {false, true, false};
        EXPECT_FALSE(rocblaslt::emptySdmaQueueOutside(queues, 2, nullptr));
        EXPECT_TRUE(rocblaslt::emptySdmaQueueOutside(queues, 3, nullptr));
        EXPECT_FALSE(rocblaslt::emptySdmaQueueOutside(queues, 3, directLast));
        EXPECT_TRUE(rocblaslt::emptySdmaQueueOutside(queues, 3, directMiddle));
        EXPECT_FALSE(rocblaslt::emptySdmaQueueOutside(nullptr, 3, nullptr));
    }

    TEST(FusedA2AEmptyQueues_pre_checkin, DirectRanksAreSelfAndSameCard)
    {
        const hipblasLtExperimentalPeerRelation_t relation[4]
            = {HIPBLASLT_EXPERIMENTAL_PEER_SAME_CARD,
               HIPBLASLT_EXPERIMENTAL_PEER_SELF,
               HIPBLASLT_EXPERIMENTAL_PEER_SAME_NODE,
               HIPBLASLT_EXPERIMENTAL_PEER_SAME_CARD};
        bool direct[4] = {};
        rocblaslt::fusedA2ADirectRanks(relation, 4, 1, true, direct);
        EXPECT_TRUE(direct[0] && direct[1] && !direct[2] && direct[3]);
        rocblaslt::fusedA2ADirectRanks(relation, 4, 1, false, direct);
        EXPECT_TRUE(!direct[0] && !direct[1] && !direct[2] && !direct[3]);
        rocblaslt::fusedA2ADirectRanks(nullptr, 4, 2, true, direct);
        EXPECT_TRUE(!direct[0] && !direct[1] && direct[2] && !direct[3]);
        EXPECT_TRUE(rocblaslt::peerRelationsValid(relation, 4, 1));
        EXPECT_FALSE(rocblaslt::peerRelationsValid(relation, 4, 0));
        EXPECT_FALSE(rocblaslt::peerRelationsValid(relation + 2, 2, 0));
    }

    TEST(FusedA2AEmptyQueues_pre_checkin, DirectRanksGetNoQueueKernargs)
    {
        void* const flags[2] = {reinterpret_cast<void*>(0x1000), reinterpret_cast<void*>(0x2000)};
        void* const recv[2]  = {reinterpret_cast<void*>(0x3000), reinterpret_cast<void*>(0x4000)};
        const hipblasLtExperimentalSdmaQueue_t queues[2] = {fakeQueue(0x10000), fakeQueue(0x20000)};
        const bool                             direct[2] = {false, true};
        const auto peers = rocblaslt::buildFusedA2APeerFields(flags, recv, 2, 0, queues, direct);
        EXPECT_EQ(peers[0][TensileLite::FUSED_A2A_SLOT_QUEUE_BUF], queues[0].queueBuf);
        EXPECT_EQ(peers[1][TensileLite::FUSED_A2A_SLOT_QUEUE_BUF], nullptr);
        EXPECT_EQ(peers[1][TensileLite::FUSED_A2A_SLOT_DOORBELL], nullptr);
        EXPECT_EQ(peers[1][TensileLite::FUSED_A2A_SLOT_BUF_PTR], recv[1]);
    }

    TEST(FusedA2AEmptyQueues_pre_checkin, APrologueNeedsOneCompleteRemoteQueue)
    {
        const hipblasLtExperimentalSdmaQueue_t none{};
        hipblasLtExperimentalSdmaQueue_t       partial = none;
        partial.queueBuf                               = reinterpret_cast<void*>(0x40000);
        const hipblasLtExperimentalSdmaQueue_t someEmpty[4]
            = {none, fakeQueue(0x10000), none, fakeQueue(0x20000)};
        const hipblasLtExperimentalSdmaQueue_t allEmpty[4] = {fakeQueue(0x10000), none, none, none};
        const hipblasLtExperimentalSdmaQueue_t oneHalf[4]
            = {none, fakeQueue(0x10000), partial, none};
        const hipblasLtExperimentalSdmaQueue_t complete[4]
            = {none, fakeQueue(0x10000), fakeQueue(0x20000), fakeQueue(0x30000)};
        EXPECT_TRUE(rocblaslt::prologueSdmaQueuesValid(someEmpty, 4, 0, true));
        EXPECT_FALSE(rocblaslt::prologueSdmaQueuesValid(allEmpty, 4, 0, true));
        EXPECT_FALSE(rocblaslt::prologueSdmaQueuesValid(oneHalf, 4, 0, true));
        EXPECT_TRUE(rocblaslt::prologueSdmaQueuesValid(&none, 1, 0, true));
        EXPECT_FALSE(rocblaslt::prologueSdmaQueuesValid(someEmpty, 4, 0, false));
        EXPECT_TRUE(rocblaslt::prologueSdmaQueuesValid(complete, 4, 0, false));
        EXPECT_TRUE(rocblaslt::prologueSdmaQueuesValid(&none, 1, 0, false));
    }

#ifdef HIPBLASLT_ENABLE_A2A_SDMA_CLIENTS
    // Devices 2c and 2c+1 are functions 0 and 1 of card c; 6 SDMA engines.
    TEST(FusedA2AEmptyQueues_pre_checkin, EightRanksTwoPerCardPlanAValidGfx1250Prologue)
    {
        namespace TC                    = TensileLite::Client;
        const uint32_t            world = 8;
        std::vector<TC::PciBusId> cards;
        for(uint32_t d = 0; d < world; d++)
            cards.push_back({0, 0x10 + 0x10 * (d / 2), 0, d % 2});
        std::vector<int> ranks(world);
        std::iota(ranks.begin(), ranks.end(), 0);

        for(uint32_t self = 0; self < world; self++)
        {
            hipblasLtExperimentalSdmaQueue_t queues[8] = {};
            for(const auto& q :
                TC::sdmaQueuePlan(ranks, int(self), TC::fusedA2ADirectMask(cards[self], cards), 6))
                queues[q.peer] = fakeQueue(0x10000 * (q.peer + 1));
            for(uint32_t j = 0; j < world; j++)
                EXPECT_EQ(rocblaslt::sdmaQueueEmpty(queues[j]), j / 2 == self / 2)
                    << self << " " << j;
            EXPECT_TRUE(rocblaslt::prologueSdmaQueuesValid(queues, world, self, true)) << self;
            EXPECT_FALSE(rocblaslt::prologueSdmaQueuesValid(queues, world, self, false)) << self;
        }
    }
#endif
}
