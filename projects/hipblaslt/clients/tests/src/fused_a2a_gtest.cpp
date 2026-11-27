// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// API-surface tests for the fused GEMM + all-to-all epilogue: the builder's
// single-stage family rule, attribute ranges, the completeness check run at
// descriptor attach, communicator registration, and the shape and layout
// requirements checked before solution selection.
//
// Suite names must keep their "pre_checkin" or "multi_gpu" token. The ctest
// presets in clients/tests/test_categories.yaml select by loose substring on
// that token, so a suite without one is invisible to them.

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <hipblaslt/hipblaslt.h>

#include "rocblaslt_fused_a2a_peers.hpp"

#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace
{
    bool gpuAvailable()
    {
        int deviceCount = 0;
        return hipGetDeviceCount(&deviceCount) == hipSuccess && deviceCount > 0;
    }

    bool onGfx1250()
    {
        int             device = 0;
        hipDeviceProp_t prop{};
        return hipGetDevice(&device) == hipSuccess
               && hipGetDeviceProperties(&prop, device) == hipSuccess
               && std::string(prop.gcnArchName).find("gfx1250") != std::string::npos;
    }

    // A zeroed, fine-grained flag region on the current device, sized for
    // nChannels, as hipblasLtSetDeviceComm requires of the caller.
    struct FlagRegion
    {
        explicit FlagRegion(uint32_t nChannels)
        {
            size_t bytes = 0;
            if(hipblasLtDeviceCommFlagBytes(nChannels, &bytes) != HIPBLAS_STATUS_SUCCESS
               || hipExtMallocWithFlags(&ptr, bytes, hipDeviceMallocFinegrained) != hipSuccess)
                ptr = nullptr;
            else if(hipMemset(ptr, 0, bytes) != hipSuccess)
                ADD_FAILURE() << "hipMemset failed";
        }

        ~FlagRegion()
        {
            if(ptr)
                (void)hipFree(ptr);
        }

        FlagRegion(const FlagRegion&)            = delete;
        FlagRegion& operator=(const FlagRegion&) = delete;

        void* ptr = nullptr;
    };

    // Four plausible-looking addresses. The library stores a queue's fields
    // without interpreting them, so a test only needs them to be non-null.
    hipblasLtSdmaQueue_t fakeQueue(uintptr_t base)
    {
        hipblasLtSdmaQueue_t q{};
        q.queueBuf = reinterpret_cast<void*>(base);
        q.rptr     = reinterpret_cast<void*>(base + 0x100);
        q.wptr     = reinterpret_cast<void*>(base + 0x200);
        q.doorbell = reinterpret_cast<void*>(base + 0x300);
        return q;
    }

    /************************************************************************
     * Builder: lifecycle, the single-stage family rule, and attributes.
     * None of this needs a device.
     ***********************************************************************/

    class FusedA2ABuilder_pre_checkin : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            ASSERT_EQ(hipblasLtFusionCreate(&fused), HIPBLAS_STATUS_SUCCESS);
            ASSERT_NE(fused, nullptr);
        }

        void TearDown() override
        {
            if(fused)
                EXPECT_EQ(hipblasLtFusionDestroy(fused), HIPBLAS_STATUS_SUCCESS);
        }

        hipblasStatus_t addA2A()
        {
            return hipblasLtFusionAddEpilogue(fused, HIPBLASLT_FUSEABLE_EPILOGUE_A2A_PREFIX);
        }

        hipblasStatus_t setExtent(int64_t am)
        {
            return hipblasLtFusionSetAttribute(fused, HIPBLASLT_FUSION_A2A_EXTENT, &am, sizeof(am));
        }

        hipblasStatus_t setRecvPtrs(const std::vector<void*>& ptrs)
        {
            return hipblasLtFusionSetAttribute(
                fused, HIPBLASLT_FUSION_A2A_RECV_PTRS, ptrs.data(), ptrs.size() * sizeof(void*));
        }

        hipblasStatus_t setQueues(const std::vector<hipblasLtSdmaQueue_t>& queues)
        {
            return hipblasLtFusionSetAttribute(fused,
                                               HIPBLASLT_FUSION_A2A_SDMA_QUEUES,
                                               queues.data(),
                                               queues.size() * sizeof(hipblasLtSdmaQueue_t));
        }

        hipblasStatus_t addPrologue()
        {
            return hipblasLtFusionAddPrologue(fused, HIPBLASLT_FUSEABLE_PROLOGUE_A2A_PREFIX);
        }

        hipblasStatus_t setPeerBPtrs(const std::vector<void*>& ptrs)
        {
            return hipblasLtFusionSetAttribute(
                fused, HIPBLASLT_FUSION_A2A_PEER_B_PTRS, ptrs.data(), ptrs.size() * sizeof(void*));
        }

        hipblasStatus_t setGatherBuffer(uintptr_t address)
        {
            void* buffer = reinterpret_cast<void*>(address);
            return hipblasLtFusionSetAttribute(
                fused, HIPBLASLT_FUSION_A2A_GATHER_BUFFER, &buffer, sizeof(buffer));
        }

        hipblasLtFusionDescriptor_t fused = nullptr;
    };

    TEST(FusedA2ALifecycle_pre_checkin, CreateRejectsNullOut)
    {
        EXPECT_EQ(hipblasLtFusionCreate(nullptr), HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST(FusedA2ALifecycle_pre_checkin, DestroyAcceptsNull)
    {
        EXPECT_EQ(hipblasLtFusionDestroy(nullptr), HIPBLAS_STATUS_SUCCESS);
    }

    TEST(FusedA2ALifecycle_pre_checkin, AddRejectsNullDescriptor)
    {
        EXPECT_EQ(hipblasLtFusionAddEpilogue(nullptr, HIPBLASLT_FUSEABLE_EPILOGUE_A2A_PREFIX),
                  HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST_F(FusedA2ABuilder_pre_checkin, AddAcceptsAllToAll)
    {
        EXPECT_EQ(addA2A(), HIPBLAS_STATUS_SUCCESS);
    }

    TEST_F(FusedA2ABuilder_pre_checkin, AddRejectsUnrecognizedStage)
    {
        EXPECT_EQ(hipblasLtFusionAddEpilogue(fused, static_cast<hipblasLtFuseableEpilogue_t>(4242)),
                  HIPBLAS_STATUS_INVALID_VALUE);
    }

    // The collective family holds one stage, so a second all-to-all is rejected
    // at the call expressing the mistake rather than at launch.
    TEST_F(FusedA2ABuilder_pre_checkin, AddRejectsDuplicateAllToAll)
    {
        ASSERT_EQ(addA2A(), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(addA2A(), HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST_F(FusedA2ABuilder_pre_checkin, SetAttributeRejectsNullArguments)
    {
        const int64_t am = 512;
        EXPECT_EQ(
            hipblasLtFusionSetAttribute(nullptr, HIPBLASLT_FUSION_A2A_EXTENT, &am, sizeof(am)),
            HIPBLAS_STATUS_INVALID_VALUE);
        EXPECT_EQ(
            hipblasLtFusionSetAttribute(fused, HIPBLASLT_FUSION_A2A_EXTENT, nullptr, sizeof(am)),
            HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST_F(FusedA2ABuilder_pre_checkin, SetAttributeRejectsUnknownAttribute)
    {
        const int64_t value = 1;
        EXPECT_EQ(hipblasLtFusionSetAttribute(
                      fused, static_cast<hipblasLtFusionAttribute_t>(9999), &value, sizeof(value)),
                  HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST_F(FusedA2ABuilder_pre_checkin, ExtentMustBePositiveAndCorrectlySized)
    {
        EXPECT_EQ(setExtent(512), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(setExtent(0), HIPBLAS_STATUS_INVALID_VALUE);
        EXPECT_EQ(setExtent(-8), HIPBLAS_STATUS_INVALID_VALUE);

        const int32_t narrow = 512;
        EXPECT_EQ(hipblasLtFusionSetAttribute(
                      fused, HIPBLASLT_FUSION_A2A_EXTENT, &narrow, sizeof(narrow)),
                  HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST_F(FusedA2ABuilder_pre_checkin, CompletionModeAcceptsInKernelOnly)
    {
        hipblasLtA2ACompletionMode_t mode = HIPBLASLT_A2A_COMPLETION_IN_KERNEL_FULL;
        EXPECT_EQ(hipblasLtFusionSetAttribute(
                      fused, HIPBLASLT_FUSION_A2A_COMPLETION_MODE, &mode, sizeof(mode)),
                  HIPBLAS_STATUS_SUCCESS);

        // Value 1 is reserved for the deferred mode, which ships with the
        // primitive a caller would wait on and not before it.
        mode = static_cast<hipblasLtA2ACompletionMode_t>(1);
        EXPECT_EQ(hipblasLtFusionSetAttribute(
                      fused, HIPBLASLT_FUSION_A2A_COMPLETION_MODE, &mode, sizeof(mode)),
                  HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST_F(FusedA2ABuilder_pre_checkin, PerRankArraysAreSizedInWholeEntries)
    {
        EXPECT_EQ(setRecvPtrs({reinterpret_cast<void*>(0x1000)}), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(setQueues({fakeQueue(0x2000)}), HIPBLAS_STATUS_SUCCESS);

        void* one = reinterpret_cast<void*>(0x1000);
        EXPECT_EQ(hipblasLtFusionSetAttribute(fused, HIPBLASLT_FUSION_A2A_RECV_PTRS, &one, 0),
                  HIPBLAS_STATUS_INVALID_VALUE);
        EXPECT_EQ(hipblasLtFusionSetAttribute(
                      fused, HIPBLASLT_FUSION_A2A_RECV_PTRS, &one, sizeof(void*) + 1),
                  HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST_F(FusedA2ABuilder_pre_checkin, PerRankArraysAreBoundedByTheMaximumWorld)
    {
        const std::vector<void*> tooMany(HIPBLASLT_DEVICE_COMM_MAX_WORLD + 1,
                                         reinterpret_cast<void*>(0x1000));
        EXPECT_EQ(setRecvPtrs(tooMany), HIPBLAS_STATUS_INVALID_VALUE);

        const std::vector<hipblasLtSdmaQueue_t> tooManyQueues(HIPBLASLT_DEVICE_COMM_MAX_WORLD + 1,
                                                              fakeQueue(0x2000));
        EXPECT_EQ(setQueues(tooManyQueues), HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST(FusedA2ALifecycle_pre_checkin, PrologueAddRejectsNullDescriptor)
    {
        EXPECT_EQ(hipblasLtFusionAddPrologue(nullptr, HIPBLASLT_FUSEABLE_PROLOGUE_A2A_PREFIX),
                  HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST_F(FusedA2ABuilder_pre_checkin, PrologueAddAcceptsAllToAll)
    {
        EXPECT_EQ(addPrologue(), HIPBLAS_STATUS_SUCCESS);
    }

    TEST_F(FusedA2ABuilder_pre_checkin, PrologueAddRejectsUnrecognizedStage)
    {
        EXPECT_EQ(hipblasLtFusionAddPrologue(fused, static_cast<hipblasLtFuseablePrologue_t>(4242)),
                  HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST_F(FusedA2ABuilder_pre_checkin, PrologueAddRejectsDuplicateAllToAll)
    {
        ASSERT_EQ(addPrologue(), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(addPrologue(), HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST_F(FusedA2ABuilder_pre_checkin, PrologueDoesNotJoinAnEpilogue)
    {
        ASSERT_EQ(addA2A(), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(addPrologue(), HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST_F(FusedA2ABuilder_pre_checkin, EpilogueDoesNotJoinAPrologue)
    {
        ASSERT_EQ(addPrologue(), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(addA2A(), HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST_F(FusedA2ABuilder_pre_checkin, StageValuesAreRejectedOnTheOtherSide)
    {
        static_assert(HIPBLASLT_FUSEABLE_PROLOGUE_A2A_PREFIX >= 64);
        EXPECT_EQ(hipblasLtFusionAddEpilogue(fused,
                                             static_cast<hipblasLtFuseableEpilogue_t>(
                                                 HIPBLASLT_FUSEABLE_PROLOGUE_A2A_PREFIX)),
                  HIPBLAS_STATUS_INVALID_VALUE);
        EXPECT_EQ(hipblasLtFusionAddPrologue(fused,
                                             static_cast<hipblasLtFuseablePrologue_t>(
                                                 HIPBLASLT_FUSEABLE_EPILOGUE_A2A_PREFIX)),
                  HIPBLAS_STATUS_INVALID_VALUE);
        EXPECT_EQ(addA2A(), HIPBLAS_STATUS_SUCCESS);
    }

    TEST_F(FusedA2ABuilder_pre_checkin, PeerBPtrsAreSizedAndBoundedLikeTheOtherPerRankArrays)
    {
        EXPECT_EQ(setPeerBPtrs({reinterpret_cast<void*>(0x1000)}), HIPBLAS_STATUS_SUCCESS);

        void* one = reinterpret_cast<void*>(0x1000);
        EXPECT_EQ(hipblasLtFusionSetAttribute(fused, HIPBLASLT_FUSION_A2A_PEER_B_PTRS, &one, 0),
                  HIPBLAS_STATUS_INVALID_VALUE);
        EXPECT_EQ(hipblasLtFusionSetAttribute(
                      fused, HIPBLASLT_FUSION_A2A_PEER_B_PTRS, &one, sizeof(void*) + 1),
                  HIPBLAS_STATUS_INVALID_VALUE);

        const std::vector<void*> tooMany(HIPBLASLT_DEVICE_COMM_MAX_WORLD + 1,
                                         reinterpret_cast<void*>(0x1000));
        EXPECT_EQ(setPeerBPtrs(tooMany), HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST_F(FusedA2ABuilder_pre_checkin, GatherBufferMustBe128ByteAligned)
    {
        EXPECT_EQ(setGatherBuffer(0x1000), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(setGatherBuffer(0x1080), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(setGatherBuffer(0x1040), HIPBLAS_STATUS_INVALID_VALUE);

        void* buffer = reinterpret_cast<void*>(0x1000);
        EXPECT_EQ(
            hipblasLtFusionSetAttribute(fused, HIPBLASLT_FUSION_A2A_GATHER_BUFFER, &buffer, 4),
            HIPBLAS_STATUS_INVALID_VALUE);
    }

    /************************************************************************
     * Attach: the descriptor stops being a work in progress here, so this is
     * where a stage's required parameters must all be present.
     ***********************************************************************/

    class FusedA2AAttach_pre_checkin : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            ASSERT_EQ(hipblasLtMatmulDescCreate(&matmulDesc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
                      HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtFusionCreate(&fused), HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtFusionAddEpilogue(fused, HIPBLASLT_FUSEABLE_EPILOGUE_A2A_PREFIX),
                      HIPBLAS_STATUS_SUCCESS);
        }

        void TearDown() override
        {
            if(fused)
                EXPECT_EQ(hipblasLtFusionDestroy(fused), HIPBLAS_STATUS_SUCCESS);
            if(matmulDesc)
                EXPECT_EQ(hipblasLtMatmulDescDestroy(matmulDesc), HIPBLAS_STATUS_SUCCESS);
        }

        // Fills in everything a one-rank all-to-all needs.
        void completeForOneRank()
        {
            const int64_t am = 512;
            ASSERT_EQ(
                hipblasLtFusionSetAttribute(fused, HIPBLASLT_FUSION_A2A_EXTENT, &am, sizeof(am)),
                HIPBLAS_STATUS_SUCCESS);
            void* recv = reinterpret_cast<void*>(0x1000);
            ASSERT_EQ(hipblasLtFusionSetAttribute(
                          fused, HIPBLASLT_FUSION_A2A_RECV_PTRS, &recv, sizeof(recv)),
                      HIPBLAS_STATUS_SUCCESS);
            hipblasLtSdmaQueue_t queue = fakeQueue(0x2000);
            ASSERT_EQ(hipblasLtFusionSetAttribute(
                          fused, HIPBLASLT_FUSION_A2A_SDMA_QUEUES, &queue, sizeof(queue)),
                      HIPBLAS_STATUS_SUCCESS);
        }

        hipblasStatus_t attach()
        {
            return hipblasLtMatmulDescSetAttribute(
                matmulDesc, HIPBLASLT_MATMUL_DESC_FUSED_EPILOGUE, &fused, sizeof(fused));
        }

        hipblasLtMatmulDesc_t              matmulDesc = nullptr;
        hipblasLtFusionDescriptor_t        fused      = nullptr;
    };

    TEST_F(FusedA2AAttach_pre_checkin, CompleteDescriptorAttaches)
    {
        completeForOneRank();
        EXPECT_EQ(attach(), HIPBLAS_STATUS_SUCCESS);
    }

    TEST_F(FusedA2AAttach_pre_checkin, AttachedDescriptorReadsBack)
    {
        completeForOneRank();
        ASSERT_EQ(attach(), HIPBLAS_STATUS_SUCCESS);

        hipblasLtFusionDescriptor_t        readBack = nullptr;
        size_t                             written  = 0;
        EXPECT_EQ(hipblasLtMatmulDescGetAttribute(matmulDesc,
                                                  HIPBLASLT_MATMUL_DESC_FUSED_EPILOGUE,
                                                  &readBack,
                                                  sizeof(readBack),
                                                  &written),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(written, sizeof(readBack));
        EXPECT_EQ(readBack, fused);
    }

    TEST(FusedA2APrologueAttach_pre_checkin, AttachedPrologueReadsBackAndDetaches)
    {
        hipblasLtMatmulDesc_t              matmulDesc = nullptr;
        hipblasLtFusionDescriptor_t        prologue   = nullptr;
        ASSERT_EQ(hipblasLtMatmulDescCreate(&matmulDesc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtFusionCreate(&prologue), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtFusionAddPrologue(prologue, HIPBLASLT_FUSEABLE_PROLOGUE_A2A_PREFIX),
                  HIPBLAS_STATUS_SUCCESS);

        EXPECT_EQ(
            hipblasLtMatmulDescSetAttribute(
                matmulDesc, HIPBLASLT_MATMUL_DESC_FUSED_PROLOGUE, &prologue, sizeof(prologue)),
            HIPBLAS_STATUS_SUCCESS);

        hipblasLtFusionDescriptor_t        readBack = nullptr;
        size_t                             written  = 0;
        EXPECT_EQ(hipblasLtMatmulDescGetAttribute(matmulDesc,
                                                  HIPBLASLT_MATMUL_DESC_FUSED_PROLOGUE,
                                                  &readBack,
                                                  sizeof(readBack),
                                                  &written),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(written, sizeof(readBack));
        EXPECT_EQ(readBack, prologue);

        hipblasLtFusionDescriptor_t none = nullptr;
        EXPECT_EQ(hipblasLtMatmulDescSetAttribute(
                      matmulDesc, HIPBLASLT_MATMUL_DESC_FUSED_PROLOGUE, &none, sizeof(none)),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(hipblasLtMatmulDescGetAttribute(matmulDesc,
                                                  HIPBLASLT_MATMUL_DESC_FUSED_PROLOGUE,
                                                  &readBack,
                                                  sizeof(readBack),
                                                  &written),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(readBack, nullptr);

        EXPECT_EQ(hipblasLtFusionDestroy(prologue), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(hipblasLtMatmulDescDestroy(matmulDesc), HIPBLAS_STATUS_SUCCESS);
    }

    /************************************************************************
     * Empty queue entries: the ranks a gfx1250 epilogue writes directly.
     ***********************************************************************/

    TEST(FusedA2AEmptyQueues_pre_checkin, OnlyAnAllNullEntryOutsideTheDirectRanksCounts)
    {
        hipblasLtSdmaQueue_t partial = fakeQueue(0x30000);
        partial.queueBuf             = nullptr;
        const hipblasLtSdmaQueue_t queues[3] = {fakeQueue(0x10000), partial, hipblasLtSdmaQueue_t{}};
        const bool                 directLast[3]   = {false, false, true};
        const bool                 directMiddle[3] = {false, true, false};
        EXPECT_FALSE(rocblaslt::emptySdmaQueueOutside(queues, 2, nullptr));
        EXPECT_TRUE(rocblaslt::emptySdmaQueueOutside(queues, 3, nullptr));
        EXPECT_FALSE(rocblaslt::emptySdmaQueueOutside(queues, 3, directLast));
        EXPECT_TRUE(rocblaslt::emptySdmaQueueOutside(queues, 3, directMiddle));
        EXPECT_FALSE(rocblaslt::emptySdmaQueueOutside(nullptr, 3, nullptr));
    }

    TEST(FusedA2AEmptyQueues_pre_checkin, DirectRanksAreSelfAndSameCard)
    {
        const hipblasLtPeerRelation_t relation[4] = {HIPBLASLT_PEER_SAME_CARD,
                                                     HIPBLASLT_PEER_SELF,
                                                     HIPBLASLT_PEER_SAME_NODE,
                                                     HIPBLASLT_PEER_SAME_CARD};
        bool                          direct[4]   = {};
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
        const hipblasLtSdmaQueue_t queues[2] = {fakeQueue(0x10000), fakeQueue(0x20000)};
        const bool                 direct[2] = {false, true};
        const auto peers = rocblaslt::buildFusedA2APeerFields(flags, recv, 2, 0, queues, direct);
        EXPECT_EQ(peers[0][TensileLite::FUSED_A2A_SLOT_QUEUE_BUF], queues[0].queueBuf);
        EXPECT_EQ(peers[1][TensileLite::FUSED_A2A_SLOT_QUEUE_BUF], nullptr);
        EXPECT_EQ(peers[1][TensileLite::FUSED_A2A_SLOT_DOORBELL], nullptr);
        EXPECT_EQ(peers[1][TensileLite::FUSED_A2A_SLOT_BUF_PTR], recv[1]);
    }

    /************************************************************************
     * Communicator registration.
     ***********************************************************************/

    class FusedA2AComm_pre_checkin : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            if(!gpuAvailable())
                GTEST_SKIP() << "No GPU available";
            ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);
            ASSERT_NE(flags.ptr, nullptr);
        }

        void TearDown() override
        {
            if(handle)
                EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
        }

        hipblasLtHandle_t handle = nullptr;
        // Sized for the most channels any test below registers.
        FlagRegion flags{4};
    };

    TEST(FusedA2ACommFlagBytes_pre_checkin, RejectsZeroChannelsAndNullOut)
    {
        size_t bytes = 0;
        EXPECT_EQ(hipblasLtDeviceCommFlagBytes(0, &bytes), HIPBLAS_STATUS_INVALID_VALUE);
        EXPECT_EQ(hipblasLtDeviceCommFlagBytes(1, nullptr), HIPBLAS_STATUS_INVALID_VALUE);
    }

    // Channel c's block sits at c * one block, so a region aligned to the public
    // constant keeps every channel aligned only if the block size is a multiple of it.
    TEST(FusedA2ACommFlagBytes_pre_checkin, ScalesWithChannelsInAlignedBlocks)
    {
        size_t one = 0, four = 0;
        ASSERT_EQ(hipblasLtDeviceCommFlagBytes(1, &one), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtDeviceCommFlagBytes(4, &four), HIPBLAS_STATUS_SUCCESS);
        EXPECT_GT(one, 0u);
        EXPECT_EQ(four, 4 * one);
        EXPECT_EQ(one % HIPBLASLT_DEVICE_COMM_FLAG_ALIGNMENT, 0u);
    }

    TEST_F(FusedA2AComm_pre_checkin, RejectsInvalidRankAndWorld)
    {
        void* const one[1] = {flags.ptr};
        EXPECT_EQ(hipblasLtSetDeviceComm(handle, 1, 1, 1, one, nullptr),
                  HIPBLAS_STATUS_INVALID_VALUE);
        EXPECT_EQ(hipblasLtSetDeviceComm(handle, 0, 0, 1, one, nullptr),
                  HIPBLAS_STATUS_INVALID_VALUE);
        const std::vector<void*> tooMany(HIPBLASLT_DEVICE_COMM_MAX_WORLD + 1, flags.ptr);
        EXPECT_EQ(hipblasLtSetDeviceComm(
                      handle, 0, HIPBLASLT_DEVICE_COMM_MAX_WORLD + 1, 1, tooMany.data(), nullptr),
                  HIPBLAS_STATUS_INVALID_VALUE);
        EXPECT_EQ(hipblasLtSetDeviceComm(handle, 0, 1, 0, one, nullptr),
                  HIPBLAS_STATUS_INVALID_VALUE);
        EXPECT_EQ(hipblasLtSetDeviceComm(handle, 0, 1, 1, nullptr, nullptr),
                  HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST(FusedA2ACommHandle_pre_checkin, RejectsNullHandle)
    {
        void* const one[1] = {reinterpret_cast<void*>(HIPBLASLT_DEVICE_COMM_FLAG_ALIGNMENT)};
        EXPECT_EQ(hipblasLtSetDeviceComm(nullptr, 0, 1, 1, one, nullptr),
                  HIPBLAS_STATUS_NOT_INITIALIZED);
    }

    TEST_F(FusedA2AComm_pre_checkin, RegistersOnceAndOnlyOnce)
    {
        void* const one[1] = {flags.ptr};
        ASSERT_EQ(hipblasLtSetDeviceComm(handle, 0, 1, 1, one, nullptr), HIPBLAS_STATUS_SUCCESS);
        // A second call fails whether or not its arguments match, which is what
        // makes world immutable.
        EXPECT_EQ(hipblasLtSetDeviceComm(handle, 0, 1, 1, one, nullptr),
                  HIPBLAS_STATUS_INVALID_VALUE);
        EXPECT_EQ(hipblasLtSetDeviceComm(handle, 0, 1, 4, one, nullptr),
                  HIPBLAS_STATUS_INVALID_VALUE);
    }

    // Every entry is checked, the peer's as well as this rank's own, and a
    // rejected call leaves nothing registered.
    TEST_F(FusedA2AComm_pre_checkin, RejectsNullOrMisalignedEntries)
    {
        char* const base = static_cast<char*>(flags.ptr);

        void* const nullPeer[2] = {base, nullptr};
        EXPECT_EQ(hipblasLtSetDeviceComm(handle, 0, 2, 1, nullPeer, nullptr),
                  HIPBLAS_STATUS_INVALID_VALUE);

        void* const misalignedOwn[2] = {base + 8, base};
        EXPECT_EQ(hipblasLtSetDeviceComm(handle, 0, 2, 1, misalignedOwn, nullptr),
                  HIPBLAS_STATUS_INVALID_VALUE);

        void* const misalignedPeer[2] = {base, base + HIPBLASLT_DEVICE_COMM_FLAG_ALIGNMENT / 2};
        EXPECT_EQ(hipblasLtSetDeviceComm(handle, 0, 2, 1, misalignedPeer, nullptr),
                  HIPBLAS_STATUS_INVALID_VALUE);

        void* const one[1] = {base};
        EXPECT_EQ(hipblasLtSetDeviceComm(handle, 0, 1, 1, one, nullptr), HIPBLAS_STATUS_SUCCESS);
    }

    // Only this rank's own entry can be inspected, so a peer entry that is not device memory
    // on this device still registers.
    TEST_F(FusedA2AComm_pre_checkin, RejectsOwnEntryNotOnThisDevice)
    {
        alignas(HIPBLASLT_DEVICE_COMM_FLAG_ALIGNMENT) static char
            host[HIPBLASLT_DEVICE_COMM_FLAG_ALIGNMENT];

        void* const hostOwn[2] = {host, flags.ptr};
        EXPECT_EQ(hipblasLtSetDeviceComm(handle, 0, 2, 1, hostOwn, nullptr),
                  HIPBLAS_STATUS_INVALID_VALUE);

        int deviceCount = 0, device = 0;
        ASSERT_EQ(hipGetDeviceCount(&deviceCount), hipSuccess);
        ASSERT_EQ(hipGetDevice(&device), hipSuccess);
        if(deviceCount > 1)
        {
            ASSERT_EQ(hipSetDevice((device + 1) % deviceCount), hipSuccess);
            FlagRegion other{1};
            ASSERT_EQ(hipSetDevice(device), hipSuccess);
            void* const otherOwn[1] = {other.ptr};
            EXPECT_EQ(hipblasLtSetDeviceComm(handle, 0, 1, 1, otherOwn, nullptr),
                      HIPBLAS_STATUS_INVALID_VALUE);
        }

        void* const hostPeer[2] = {flags.ptr, host};
        EXPECT_EQ(hipblasLtSetDeviceComm(handle, 0, 2, 1, hostPeer, nullptr),
                  HIPBLAS_STATUS_SUCCESS);
    }

    TEST_F(FusedA2AComm_pre_checkin, MultipleChannelsRegister)
    {
        void* const one[1] = {flags.ptr};
        EXPECT_EQ(hipblasLtSetDeviceComm(handle, 0, 1, 4, one, nullptr), HIPBLAS_STATUS_SUCCESS);
    }

    TEST_F(FusedA2AComm_pre_checkin, RejectsPeerRelationsWithoutExactlyOneSelfAtRank)
    {
        void* const                   two[2] = {flags.ptr, flags.ptr};
        const hipblasLtPeerRelation_t noSelf[2]
            = {HIPBLASLT_PEER_SAME_CARD, HIPBLASLT_PEER_SAME_NODE};
        const hipblasLtPeerRelation_t twoSelf[2] = {HIPBLASLT_PEER_SELF, HIPBLASLT_PEER_SELF};
        const hipblasLtPeerRelation_t unknown[2]
            = {HIPBLASLT_PEER_SELF, static_cast<hipblasLtPeerRelation_t>(3)};
        const hipblasLtPeerRelation_t valid[2] = {HIPBLASLT_PEER_SELF, HIPBLASLT_PEER_SAME_CARD};
        EXPECT_EQ(hipblasLtSetDeviceComm(handle, 0, 2, 1, two, noSelf),
                  HIPBLAS_STATUS_INVALID_VALUE);
        EXPECT_EQ(hipblasLtSetDeviceComm(handle, 0, 2, 1, two, twoSelf),
                  HIPBLAS_STATUS_INVALID_VALUE);
        EXPECT_EQ(hipblasLtSetDeviceComm(handle, 0, 2, 1, two, unknown),
                  HIPBLAS_STATUS_INVALID_VALUE);
        EXPECT_EQ(hipblasLtSetDeviceComm(handle, 1, 2, 1, two, valid),
                  HIPBLAS_STATUS_INVALID_VALUE);
        EXPECT_EQ(hipblasLtSetDeviceComm(handle, 0, 2, 1, two, valid), HIPBLAS_STATUS_SUCCESS);
    }

    // Two handles, each a rank owning one region, register against the same pair
    // of addresses. The handles only borrow the regions, so destroying them
    // leaves both regions to the caller, which frees them afterwards.
    TEST(FusedA2ACommPeers_pre_checkin, TwoRanksOneDeviceRegister)
    {
        if(!gpuAvailable())
            GTEST_SKIP() << "No GPU available";

        constexpr uint32_t kWorld = 2;

        FlagRegion  region0{1}, region1{1};
        void* const peers[kWorld] = {region0.ptr, region1.ptr};
        ASSERT_NE(peers[0], nullptr);
        ASSERT_NE(peers[1], nullptr);

        for(uint32_t r = 0; r < kWorld; ++r)
        {
            hipblasLtHandle_t handle = nullptr;
            ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);
            EXPECT_EQ(hipblasLtSetDeviceComm(handle, r, kWorld, 1, peers, nullptr),
                      HIPBLAS_STATUS_SUCCESS)
                << "rank " << r;
            EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
        }
    }

    struct DeviceBuffer
    {
        explicit DeviceBuffer(size_t bytes)
        {
            if(bytes == 0 || hipMalloc(&ptr, bytes) != hipSuccess)
                ptr = nullptr;
            else if(hipMemset(ptr, 0, bytes) != hipSuccess)
                ADD_FAILURE() << "hipMemset failed";
        }

        ~DeviceBuffer()
        {
            if(ptr)
                (void)hipFree(ptr);
        }

        DeviceBuffer(const DeviceBuffer&)            = delete;
        DeviceBuffer& operator=(const DeviceBuffer&) = delete;

        void* ptr = nullptr;
    };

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

    /************************************************************************
     * Dispatch: the shape and layout requirements, checked where both the
     * communicator and D's layout are in hand.
     ***********************************************************************/

    class FusedA2ADispatch_pre_checkin : public ::testing::Test
    {
    protected:
        static constexpr int64_t kM   = 1024;
        static constexpr int64_t kN   = 512;
        static constexpr int64_t kK   = 256;
        static constexpr int64_t kLdd = kM;

        void SetUp() override
        {
            if(!gpuAvailable())
                GTEST_SKIP() << "No GPU available";
            ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatmulDescCreate(&matmulDesc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
                      HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatmulPreferenceCreate(&pref), HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtFusionCreate(&fused), HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtFusionAddEpilogue(fused, HIPBLASLT_FUSEABLE_EPILOGUE_A2A_PREFIX),
                      HIPBLAS_STATUS_SUCCESS);

            ASSERT_EQ(hipblasLtMatrixLayoutCreate(&Adesc, HIP_R_16BF, kM, kK, kM),
                      HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatrixLayoutCreate(&Bdesc, HIP_R_16BF, kK, kN, kK),
                      HIPBLAS_STATUS_SUCCESS);
        }

        void TearDown() override
        {
            for(hipblasLtMatrixLayout_t layout : {Adesc, Bdesc, Ddesc})
                if(layout)
                    EXPECT_EQ(hipblasLtMatrixLayoutDestroy(layout), HIPBLAS_STATUS_SUCCESS);
            if(fused)
                EXPECT_EQ(hipblasLtFusionDestroy(fused), HIPBLAS_STATUS_SUCCESS);
            if(pref)
                EXPECT_EQ(hipblasLtMatmulPreferenceDestroy(pref), HIPBLAS_STATUS_SUCCESS);
            if(matmulDesc)
                EXPECT_EQ(hipblasLtMatmulDescDestroy(matmulDesc), HIPBLAS_STATUS_SUCCESS);
            if(handle)
                EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
        }

        void registerOneRank(const hipblasLtPeerRelation_t* relation = nullptr)
        {
            ASSERT_NE(flags.ptr, nullptr);
            void* const one[1] = {flags.ptr};
            ASSERT_EQ(hipblasLtSetDeviceComm(handle, 0, 1, 1, one, relation),
                      HIPBLAS_STATUS_SUCCESS);
        }

        // A descriptor a one-rank group can actually run, so each test can move
        // exactly one thing out of range.
        void completeAndAttach(int64_t am = 512)
        {
            ASSERT_EQ(
                hipblasLtFusionSetAttribute(fused, HIPBLASLT_FUSION_A2A_EXTENT, &am, sizeof(am)),
                HIPBLAS_STATUS_SUCCESS);
            void* recv = reinterpret_cast<void*>(0x1000);
            ASSERT_EQ(hipblasLtFusionSetAttribute(
                          fused, HIPBLASLT_FUSION_A2A_RECV_PTRS, &recv, sizeof(recv)),
                      HIPBLAS_STATUS_SUCCESS);
            hipblasLtSdmaQueue_t queue = fakeQueue(0x2000);
            ASSERT_EQ(hipblasLtFusionSetAttribute(
                          fused, HIPBLASLT_FUSION_A2A_SDMA_QUEUES, &queue, sizeof(queue)),
                      HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatmulDescSetAttribute(matmulDesc,
                                                      HIPBLASLT_MATMUL_DESC_FUSED_EPILOGUE,
                                                      &fused,
                                                      sizeof(fused)),
                      HIPBLAS_STATUS_SUCCESS);
        }

        void makeD(hipDataType type = HIP_R_16BF, int64_t m = kM, int64_t ld = kLdd)
        {
            ASSERT_EQ(hipblasLtMatrixLayoutCreate(&Ddesc, type, m, kN, ld),
                      HIPBLAS_STATUS_SUCCESS);
        }

        void transposeA()
        {
            const hipblasOperation_t op = HIPBLAS_OP_T;
            ASSERT_EQ(hipblasLtMatmulDescSetAttribute(
                          matmulDesc, HIPBLASLT_MATMUL_DESC_TRANSA, &op, sizeof(op)),
                      HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatrixLayoutDestroy(Adesc), HIPBLAS_STATUS_SUCCESS);
            Adesc = nullptr;
            ASSERT_EQ(hipblasLtMatrixLayoutCreate(&Adesc, HIP_R_16BF, kK, kM, kK),
                      HIPBLAS_STATUS_SUCCESS);
        }

        void detach()
        {
            hipblasLtFusionDescriptor_t none = nullptr;
            ASSERT_EQ(hipblasLtMatmulDescSetAttribute(
                          matmulDesc, HIPBLASLT_MATMUL_DESC_FUSED_EPILOGUE, &none, sizeof(none)),
                      HIPBLAS_STATUS_SUCCESS);
        }

        hipblasStatus_t heuristic(hipblasLtMatmulHeuristicResult_t* result   = nullptr,
                                  int*                              returned = nullptr)
        {
            hipblasLtMatmulHeuristicResult_t scratch[1] = {};
            int                              count      = 0;
            return hipblasLtMatmulAlgoGetHeuristic(handle,
                                                   matmulDesc,
                                                   Adesc,
                                                   Bdesc,
                                                   Ddesc,
                                                   Ddesc,
                                                   pref,
                                                   1,
                                                   result ? result : scratch,
                                                   returned ? returned : &count);
        }

        hipblasLtHandle_t                  handle     = nullptr;
        hipblasLtMatmulDesc_t              matmulDesc = nullptr;
        hipblasLtMatmulPreference_t        pref       = nullptr;
        hipblasLtFusionDescriptor_t        fused      = nullptr;
        hipblasLtMatrixLayout_t            Adesc      = nullptr;
        hipblasLtMatrixLayout_t            Bdesc      = nullptr;
        hipblasLtMatrixLayout_t            Ddesc      = nullptr;
        FlagRegion                         flags{1};
    };

    TEST_F(FusedA2ADispatch_pre_checkin, DetachRestoresThePlainHeuristic)
    {
        transposeA();
        makeD();

        hipblasLtMatmulHeuristicResult_t plain    = {};
        int                              returned = 0;
        ASSERT_EQ(heuristic(&plain, &returned), HIPBLAS_STATUS_SUCCESS);
        if(returned == 0)
            GTEST_SKIP() << "no plain BF16 TN solution in the loaded library";

        registerOneRank();
        completeAndAttach();
        hipblasLtMatmulHeuristicResult_t fusedResult = {};
        returned                                     = 0;
        ASSERT_EQ(heuristic(&fusedResult, &returned), HIPBLAS_STATUS_SUCCESS);
        if(returned == 0)
            GTEST_SKIP() << "no fused BF16 TN solution in the loaded library";
        ASSERT_NE(memcmp(fusedResult.algo.data, plain.algo.data, sizeof(plain.algo.data)), 0);
        detach();

        hipblasLtMatmulHeuristicResult_t afterDetach = {};
        returned                                     = 0;
        ASSERT_EQ(heuristic(&afterDetach, &returned), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(returned, 1);
        EXPECT_EQ(memcmp(afterDetach.algo.data, plain.algo.data, sizeof(plain.algo.data)), 0);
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
        ASSERT_EQ(hipblasLtFusionSetAttribute(
                      fused, HIPBLASLT_FUSION_COMM_CHANNEL, &channel, sizeof(channel)),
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
        ASSERT_EQ(
            hipblasLtFusionSetAttribute(fused, HIPBLASLT_FUSION_A2A_RECV_PTRS, recv, sizeof(recv)),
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

    TEST_F(FusedA2ADispatch_pre_checkin, RejectsMissingExtent)
    {
        registerOneRank();
        void* recv = reinterpret_cast<void*>(0x1000);
        ASSERT_EQ(
            hipblasLtFusionSetAttribute(fused, HIPBLASLT_FUSION_A2A_RECV_PTRS, &recv, sizeof(recv)),
            HIPBLAS_STATUS_SUCCESS);
        hipblasLtSdmaQueue_t queue = fakeQueue(0x2000);
        ASSERT_EQ(hipblasLtFusionSetAttribute(
                      fused, HIPBLASLT_FUSION_A2A_SDMA_QUEUES, &queue, sizeof(queue)),
                  HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtMatmulDescSetAttribute(matmulDesc,
                                                  HIPBLASLT_MATMUL_DESC_FUSED_EPILOGUE,
                                                  &fused,
                                                  sizeof(fused)),
                  HIPBLAS_STATUS_SUCCESS);
        makeD();

        EXPECT_EQ(heuristic(), HIPBLAS_STATUS_INVALID_VALUE);
    }

    // One entry, matching world, so the length check is not what rejects these two.
    TEST_F(FusedA2ADispatch_pre_checkin, RejectsNullPeerEntry)
    {
        registerOneRank();
        completeAndAttach();
        makeD();

        void* recv = nullptr;
        ASSERT_EQ(
            hipblasLtFusionSetAttribute(fused, HIPBLASLT_FUSION_A2A_RECV_PTRS, &recv, sizeof(recv)),
            HIPBLAS_STATUS_SUCCESS);

        EXPECT_EQ(heuristic(), HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST_F(FusedA2ADispatch_pre_checkin, RejectsIncompleteQueueEntry)
    {
        registerOneRank();
        completeAndAttach();
        makeD();

        hipblasLtSdmaQueue_t queue = fakeQueue(0x2000);
        queue.doorbell             = nullptr;
        ASSERT_EQ(hipblasLtFusionSetAttribute(
                      fused, HIPBLASLT_FUSION_A2A_SDMA_QUEUES, &queue, sizeof(queue)),
                  HIPBLAS_STATUS_SUCCESS);

        EXPECT_EQ(heuristic(), HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST_F(FusedA2ADispatch_pre_checkin, EmptyQueueEntryIsADirectRankOnGfx1250Only)
    {
        const hipblasLtPeerRelation_t self = HIPBLASLT_PEER_SELF;
        transposeA();
        registerOneRank(&self);
        completeAndAttach();
        makeD();

        hipblasLtMatmulHeuristicResult_t result   = {};
        int                              returned = 0;
        ASSERT_EQ(heuristic(&result, &returned), HIPBLAS_STATUS_SUCCESS);
        if(returned == 0)
            GTEST_SKIP() << "no fused BF16 TN solution in the loaded library";

        const hipblasLtSdmaQueue_t empty{};
        ASSERT_EQ(hipblasLtFusionSetAttribute(
                      fused, HIPBLASLT_FUSION_A2A_SDMA_QUEUES, &empty, sizeof(empty)),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(heuristic(&result, &returned),
                  onGfx1250() ? HIPBLAS_STATUS_SUCCESS : HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST_F(FusedA2ADispatch_pre_checkin, EmptyQueueEntryIsADirectRankWithoutPeerRelations)
    {
        transposeA();
        registerOneRank();
        completeAndAttach();
        makeD();

        hipblasLtMatmulHeuristicResult_t result   = {};
        int                              returned = 0;
        ASSERT_EQ(heuristic(&result, &returned), HIPBLAS_STATUS_SUCCESS);
        if(returned == 0)
            GTEST_SKIP() << "no fused BF16 TN solution in the loaded library";

        const hipblasLtSdmaQueue_t empty{};
        ASSERT_EQ(hipblasLtFusionSetAttribute(
                      fused, HIPBLASLT_FUSION_A2A_SDMA_QUEUES, &empty, sizeof(empty)),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(heuristic(&result, &returned),
                  onGfx1250() ? HIPBLAS_STATUS_SUCCESS : HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST_F(FusedA2ADispatch_pre_checkin, RejectsMissingCommunicator)
    {
        completeAndAttach();
        makeD();
        EXPECT_EQ(heuristic(), HIPBLAS_STATUS_INVALID_VALUE);
    }

    // The same guard runs at launch, so a caller that skipped the heuristic still
    // learns about the missing communicator rather than dispatching a plain GEMM.
    TEST_F(FusedA2ADispatch_pre_checkin, MatmulRejectsMissingCommunicator)
    {
        completeAndAttach();
        makeD();

        const float alpha = 1.f;
        const float beta  = 0.f;
        EXPECT_EQ(hipblasLtMatmul(handle,
                                  matmulDesc,
                                  &alpha,
                                  nullptr,
                                  Adesc,
                                  nullptr,
                                  Bdesc,
                                  &beta,
                                  nullptr,
                                  Ddesc,
                                  nullptr,
                                  Ddesc,
                                  nullptr,
                                  nullptr,
                                  0,
                                  nullptr),
                  HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST_F(FusedA2ADispatch_pre_checkin, RejectsChannelOutsideTheCommunicator)
    {
        registerOneRank();
        completeAndAttach();
        makeD();

        const uint32_t channel = 1; // the communicator was registered with one
        ASSERT_EQ(hipblasLtFusionSetAttribute(
                      fused, HIPBLASLT_FUSION_COMM_CHANNEL, &channel, sizeof(channel)),
                  HIPBLAS_STATUS_SUCCESS);

        EXPECT_EQ(heuristic(), HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST_F(FusedA2ADispatch_pre_checkin, RejectsPerRankArraysThatDoNotMatchWorld)
    {
        registerOneRank();
        completeAndAttach();
        makeD();

        void* recv[2] = {reinterpret_cast<void*>(0x1000), reinterpret_cast<void*>(0x1100)};
        ASSERT_EQ(
            hipblasLtFusionSetAttribute(fused, HIPBLASLT_FUSION_A2A_RECV_PTRS, recv, sizeof(recv)),
            HIPBLAS_STATUS_SUCCESS);
        hipblasLtSdmaQueue_t queues[2] = {fakeQueue(0x2000), fakeQueue(0x3000)};
        ASSERT_EQ(hipblasLtFusionSetAttribute(
                      fused, HIPBLASLT_FUSION_A2A_SDMA_QUEUES, queues, sizeof(queues)),
                  HIPBLAS_STATUS_SUCCESS);

        EXPECT_EQ(heuristic(), HIPBLAS_STATUS_INVALID_VALUE);
    }

    // Each array is compared against world on its own, so one of them being right
    // does not excuse the other.
    TEST_F(FusedA2ADispatch_pre_checkin, RejectsOnePerRankArrayThatDoesNotMatchWorld)
    {
        registerOneRank();
        completeAndAttach();
        makeD();

        void* recv[2] = {reinterpret_cast<void*>(0x1000), reinterpret_cast<void*>(0x1100)};
        ASSERT_EQ(
            hipblasLtFusionSetAttribute(fused, HIPBLASLT_FUSION_A2A_RECV_PTRS, recv, sizeof(recv)),
            HIPBLAS_STATUS_SUCCESS);

        EXPECT_EQ(heuristic(), HIPBLAS_STATUS_INVALID_VALUE);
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

    TEST_F(FusedA2ADispatch_pre_checkin, RejectsExtentExceedingD)
    {
        registerOneRank();
        completeAndAttach(kM * 2);
        makeD();
        EXPECT_EQ(heuristic(), HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST_F(FusedA2ADispatch_pre_checkin, RejectsStridedFeatureAxis)
    {
        registerOneRank();
        completeAndAttach();
        makeD();

        const int32_t order = HIPBLASLT_ORDER_ROW;
        ASSERT_EQ(hipblasLtMatrixLayoutSetAttribute(
                      Ddesc, HIPBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order)),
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

    /************************************************************************
     * Prologue dispatch: B is gathered across ranks before the main loop.
     ***********************************************************************/

    class FusedA2APrologueDispatch_pre_checkin : public ::testing::Test
    {
    protected:
        static constexpr int64_t kM = 256;
        static constexpr int64_t kN = 256;
        static constexpr int64_t kK = 512;

        void SetUp() override
        {
            if(!gpuAvailable())
                GTEST_SKIP() << "No GPU available";
            ASSERT_EQ(hipblasLtCreate(&handle), HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatmulDescCreate(&matmulDesc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
                      HIPBLAS_STATUS_SUCCESS);
            const hipblasOperation_t opA = HIPBLAS_OP_T;
            ASSERT_EQ(hipblasLtMatmulDescSetAttribute(
                          matmulDesc, HIPBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA)),
                      HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatmulPreferenceCreate(&pref), HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtFusionCreate(&prologue), HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtFusionAddPrologue(prologue, HIPBLASLT_FUSEABLE_PROLOGUE_A2A_PREFIX),
                      HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtMatrixLayoutCreate(&Adesc, HIP_R_16BF, kK, kM, kK),
                      HIPBLAS_STATUS_SUCCESS);
            makeB();
            makeD();
        }

        void TearDown() override
        {
            for(hipblasLtMatrixLayout_t layout : {Adesc, Bdesc, Ddesc})
                if(layout)
                    EXPECT_EQ(hipblasLtMatrixLayoutDestroy(layout), HIPBLAS_STATUS_SUCCESS);
            for(hipblasLtFusionDescriptor_t desc : {prologue, epilogue})
                if(desc)
                    EXPECT_EQ(hipblasLtFusionDestroy(desc), HIPBLAS_STATUS_SUCCESS);
            if(pref)
                EXPECT_EQ(hipblasLtMatmulPreferenceDestroy(pref), HIPBLAS_STATUS_SUCCESS);
            if(matmulDesc)
                EXPECT_EQ(hipblasLtMatmulDescDestroy(matmulDesc), HIPBLAS_STATUS_SUCCESS);
            if(handle)
                EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
        }

        void makeB(int64_t k = kK, int64_t n = kN, int64_t ldb = kK)
        {
            if(Bdesc)
                ASSERT_EQ(hipblasLtMatrixLayoutDestroy(Bdesc), HIPBLAS_STATUS_SUCCESS);
            Bdesc = nullptr;
            ASSERT_EQ(hipblasLtMatrixLayoutCreate(&Bdesc, HIP_R_16BF, k, n, ldb),
                      HIPBLAS_STATUS_SUCCESS);
        }

        void makeD(hipDataType type = HIP_R_16BF, int64_t m = kM, int64_t n = kN)
        {
            if(Ddesc)
                ASSERT_EQ(hipblasLtMatrixLayoutDestroy(Ddesc), HIPBLAS_STATUS_SUCCESS);
            Ddesc = nullptr;
            ASSERT_EQ(hipblasLtMatrixLayoutCreate(&Ddesc, type, m, n, m), HIPBLAS_STATUS_SUCCESS);
        }

        void registerOneRank(uint32_t channels = 1)
        {
            flags = std::make_unique<FlagRegion>(channels);
            ASSERT_NE(flags->ptr, nullptr);
            void* const one[1] = {flags->ptr};
            ASSERT_EQ(hipblasLtSetDeviceComm(handle, 0, 1, channels, one, nullptr),
                      HIPBLAS_STATUS_SUCCESS);
        }

        hipblasStatus_t setPeerBPtrs(const std::vector<void*>& ptrs)
        {
            return hipblasLtFusionSetAttribute(prologue,
                                               HIPBLASLT_FUSION_A2A_PEER_B_PTRS,
                                               ptrs.data(),
                                               ptrs.size() * sizeof(void*));
        }

        hipblasStatus_t setGatherBuffer(void* buffer)
        {
            return hipblasLtFusionSetAttribute(
                prologue, HIPBLASLT_FUSION_A2A_GATHER_BUFFER, &buffer, sizeof(buffer));
        }

        hipblasStatus_t setQueues(const std::vector<hipblasLtSdmaQueue_t>& queues)
        {
            return hipblasLtFusionSetAttribute(prologue,
                                               HIPBLASLT_FUSION_A2A_SDMA_QUEUES,
                                               queues.data(),
                                               queues.size() * sizeof(hipblasLtSdmaQueue_t));
        }

        hipblasStatus_t setExtent(int64_t extent)
        {
            return hipblasLtFusionSetAttribute(
                prologue, HIPBLASLT_FUSION_A2A_EXTENT, &extent, sizeof(extent));
        }

        hipblasStatus_t attach(hipblasLtMatmulDescAttributes_t attr,
                               hipblasLtFusionDescriptor_t     desc)
        {
            return hipblasLtMatmulDescSetAttribute(matmulDesc, attr, &desc, sizeof(desc));
        }

        // A descriptor a one-rank group can run.
        void completeAndAttach(void* b      = reinterpret_cast<void*>(0x100000),
                               void* gather = reinterpret_cast<void*>(0x200000))
        {
            ASSERT_EQ(setPeerBPtrs({b}), HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(setGatherBuffer(gather), HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(setQueues({fakeQueue(0x2000)}), HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(attach(HIPBLASLT_MATMUL_DESC_FUSED_PROLOGUE, prologue),
                      HIPBLAS_STATUS_SUCCESS);
        }

        // A complete epilogue all-to-all for a one-rank group.
        void makeEpilogue()
        {
            ASSERT_EQ(hipblasLtFusionCreate(&epilogue), HIPBLAS_STATUS_SUCCESS);
            ASSERT_EQ(hipblasLtFusionAddEpilogue(epilogue, HIPBLASLT_FUSEABLE_EPILOGUE_A2A_PREFIX),
                      HIPBLAS_STATUS_SUCCESS);
            const int64_t am = kM;
            ASSERT_EQ(
                hipblasLtFusionSetAttribute(epilogue, HIPBLASLT_FUSION_A2A_EXTENT, &am, sizeof(am)),
                HIPBLAS_STATUS_SUCCESS);
            void* recv = reinterpret_cast<void*>(0x1000);
            ASSERT_EQ(hipblasLtFusionSetAttribute(
                          epilogue, HIPBLASLT_FUSION_A2A_RECV_PTRS, &recv, sizeof(recv)),
                      HIPBLAS_STATUS_SUCCESS);
            hipblasLtSdmaQueue_t queue = fakeQueue(0x2000);
            ASSERT_EQ(hipblasLtFusionSetAttribute(
                          epilogue, HIPBLASLT_FUSION_A2A_SDMA_QUEUES, &queue, sizeof(queue)),
                      HIPBLAS_STATUS_SUCCESS);
        }

        hipblasStatus_t heuristic(int* returned = nullptr)
        {
            hipblasLtMatmulHeuristicResult_t result[1] = {};
            int                              count     = 0;
            return hipblasLtMatmulAlgoGetHeuristic(handle,
                                                   matmulDesc,
                                                   Adesc,
                                                   Bdesc,
                                                   Ddesc,
                                                   Ddesc,
                                                   pref,
                                                   1,
                                                   result,
                                                   returned ? returned : &count);
        }

        bool firstAlgo(hipblasLtMatmulAlgo_t& algo)
        {
            hipblasLtMatmulHeuristicResult_t result   = {};
            int                              returned = 0;
            if(hipblasLtMatmulAlgoGetHeuristic(
                   handle, matmulDesc, Adesc, Bdesc, Ddesc, Ddesc, pref, 1, &result, &returned)
                   != HIPBLAS_STATUS_SUCCESS
               || returned == 0)
                return false;
            algo = result.algo;
            return true;
        }

        hipblasStatus_t isAlgoSupported(hipblasLtMatmulAlgo_t& algo)
        {
            const float alpha     = 1.f;
            const float beta      = 0.f;
            size_t      workspace = 0;
            return hipblaslt_ext::matmulIsAlgoSupported(
                handle, matmulDesc, &alpha, Adesc, Bdesc, &beta, Ddesc, Ddesc, algo, workspace);
        }

        hipblasStatus_t matmul(const void* a, const void* b, void* d)
        {
            const float alpha = 1.f;
            const float beta  = 0.f;
            return hipblasLtMatmul(handle,
                                   matmulDesc,
                                   &alpha,
                                   a,
                                   Adesc,
                                   b,
                                   Bdesc,
                                   &beta,
                                   d,
                                   Ddesc,
                                   d,
                                   Ddesc,
                                   nullptr,
                                   nullptr,
                                   0,
                                   nullptr);
        }

        hipblasLtHandle_t                  handle     = nullptr;
        hipblasLtMatmulDesc_t              matmulDesc = nullptr;
        hipblasLtMatmulPreference_t        pref       = nullptr;
        hipblasLtFusionDescriptor_t        prologue   = nullptr;
        hipblasLtFusionDescriptor_t        epilogue   = nullptr;
        hipblasLtMatrixLayout_t            Adesc      = nullptr;
        hipblasLtMatrixLayout_t            Bdesc      = nullptr;
        hipblasLtMatrixLayout_t            Ddesc      = nullptr;
        std::unique_ptr<FlagRegion>        flags;
    };

    TEST_F(FusedA2APrologueDispatch_pre_checkin, CompleteDescriptorPassesTheHeuristicGate)
    {
        registerOneRank();
        completeAndAttach();
        EXPECT_EQ(heuristic(), HIPBLAS_STATUS_SUCCESS);
    }

    TEST_F(FusedA2APrologueDispatch_pre_checkin, ExtentEqualToKIsAccepted)
    {
        registerOneRank();
        completeAndAttach();
        ASSERT_EQ(setExtent(kK), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(heuristic(), HIPBLAS_STATUS_SUCCESS);
    }

    TEST_F(FusedA2APrologueDispatch_pre_checkin, ExtentOtherThanKIsRejected)
    {
        registerOneRank();
        completeAndAttach();
        ASSERT_EQ(setExtent(kK / 2), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(heuristic(), HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST_F(FusedA2APrologueDispatch_pre_checkin, MissingQueuesReturnNoAlgo)
    {
        registerOneRank();
        ASSERT_EQ(setPeerBPtrs({reinterpret_cast<void*>(0x100000)}), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(setGatherBuffer(reinterpret_cast<void*>(0x200000)), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(attach(HIPBLASLT_MATMUL_DESC_FUSED_PROLOGUE, prologue), HIPBLAS_STATUS_SUCCESS);

        int returned = -1;
        EXPECT_EQ(heuristic(&returned), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(returned, 0);
    }

    TEST_F(FusedA2APrologueDispatch_pre_checkin, OwnQueueEntryMayBeEmpty)
    {
        registerOneRank();
        completeAndAttach();
        ASSERT_EQ(setQueues({hipblasLtSdmaQueue_t{}}), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(heuristic(), HIPBLAS_STATUS_SUCCESS);
    }

    TEST_F(FusedA2APrologueDispatch_pre_checkin, RejectsQueuesThatDoNotMatchWorld)
    {
        registerOneRank();
        completeAndAttach();
        ASSERT_EQ(setQueues({fakeQueue(0x2000), fakeQueue(0x3000)}), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(heuristic(), HIPBLAS_STATUS_INVALID_VALUE);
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

        hipblasLtFusionDescriptor_t noQueues = nullptr;
        ASSERT_EQ(hipblasLtFusionCreate(&noQueues), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(hipblasLtFusionAddPrologue(noQueues, HIPBLASLT_FUSEABLE_PROLOGUE_A2A_PREFIX),
                  HIPBLAS_STATUS_SUCCESS);
        std::swap(prologue, noQueues);
        ASSERT_EQ(setPeerBPtrs({reinterpret_cast<void*>(0x100000)}), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(setGatherBuffer(reinterpret_cast<void*>(0x200000)), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(attach(HIPBLASLT_MATMUL_DESC_FUSED_PROLOGUE, prologue), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(hipblasLtFusionDestroy(noQueues), HIPBLAS_STATUS_SUCCESS);

        EXPECT_EQ(isAlgoSupported(algo), HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST_F(FusedA2APrologueDispatch_pre_checkin, RejectsPeerBPtrsThatDoNotMatchWorld)
    {
        registerOneRank();
        ASSERT_EQ(setGatherBuffer(reinterpret_cast<void*>(0x200000)), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(setQueues({fakeQueue(0x2000)}), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(attach(HIPBLASLT_MATMUL_DESC_FUSED_PROLOGUE, prologue), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(heuristic(), HIPBLAS_STATUS_INVALID_VALUE);

        ASSERT_EQ(
            setPeerBPtrs({reinterpret_cast<void*>(0x100000), reinterpret_cast<void*>(0x110000)}),
            HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(heuristic(), HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST_F(FusedA2APrologueDispatch_pre_checkin, OwnPeerBEntryMayBeNull)
    {
        registerOneRank();
        completeAndAttach();
        ASSERT_EQ(setPeerBPtrs({nullptr}), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(heuristic(), HIPBLAS_STATUS_SUCCESS);
    }

    TEST_F(FusedA2APrologueDispatch_pre_checkin, RejectsMissingGatherBuffer)
    {
        registerOneRank();
        ASSERT_EQ(setPeerBPtrs({reinterpret_cast<void*>(0x100000)}), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(setQueues({fakeQueue(0x2000)}), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(attach(HIPBLASLT_MATMUL_DESC_FUSED_PROLOGUE, prologue), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(heuristic(), HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST_F(FusedA2APrologueDispatch_pre_checkin, RejectsMissingCommunicator)
    {
        completeAndAttach();
        EXPECT_EQ(heuristic(), HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST_F(FusedA2APrologueDispatch_pre_checkin, RejectsChannelOutsideTheCommunicator)
    {
        registerOneRank();
        completeAndAttach();
        const uint32_t channel = 1;
        ASSERT_EQ(hipblasLtFusionSetAttribute(
                      prologue, HIPBLASLT_FUSION_COMM_CHANNEL, &channel, sizeof(channel)),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(heuristic(), HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST_F(FusedA2APrologueDispatch_pre_checkin, RejectsBothSidesAttached)
    {
        registerOneRank();
        completeAndAttach();
        makeEpilogue();
        ASSERT_EQ(attach(HIPBLASLT_MATMUL_DESC_FUSED_EPILOGUE, epilogue), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(heuristic(), HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST_F(FusedA2APrologueDispatch_pre_checkin, RejectsAPrologueOnTheEpilogueAttribute)
    {
        registerOneRank();
        completeAndAttach();
        ASSERT_EQ(attach(HIPBLASLT_MATMUL_DESC_FUSED_PROLOGUE, nullptr), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(attach(HIPBLASLT_MATMUL_DESC_FUSED_EPILOGUE, prologue), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(heuristic(), HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST_F(FusedA2APrologueDispatch_pre_checkin, RejectsAnEpilogueOnThePrologueAttribute)
    {
        registerOneRank();
        makeEpilogue();
        ASSERT_EQ(attach(HIPBLASLT_MATMUL_DESC_FUSED_PROLOGUE, epilogue), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(heuristic(), HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST_F(FusedA2APrologueDispatch_pre_checkin, MatmulRejectsAPrologueOnTheEpilogueAttribute)
    {
        registerOneRank();
        DeviceBuffer a(kK * kM * 2), b(kK * kN * 2), d(kM * kN * 2), gather(kK * kN * 2);
        ASSERT_TRUE(a.ptr && b.ptr && d.ptr && gather.ptr);
        completeAndAttach(b.ptr, gather.ptr);
        ASSERT_EQ(attach(HIPBLASLT_MATMUL_DESC_FUSED_PROLOGUE, nullptr), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(attach(HIPBLASLT_MATMUL_DESC_FUSED_EPILOGUE, prologue), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(matmul(a.ptr, b.ptr, d.ptr), HIPBLAS_STATUS_INVALID_VALUE);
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
        ASSERT_EQ(attach(HIPBLASLT_MATMUL_DESC_FUSED_EPILOGUE, epilogue), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(isAlgoSupported(algo), HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST_F(FusedA2APrologueDispatch_pre_checkin, RejectsTransposedB)
    {
        registerOneRank();
        completeAndAttach();
        const hipblasOperation_t opB = HIPBLAS_OP_T;
        ASSERT_EQ(hipblasLtMatmulDescSetAttribute(
                      matmulDesc, HIPBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB)),
                  HIPBLAS_STATUS_SUCCESS);
        makeB(kN, kK, kK);
        EXPECT_EQ(heuristic(), HIPBLAS_STATUS_INVALID_VALUE);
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

    TEST_F(FusedA2APrologueDispatch_pre_checkin, RejectsLdbOtherThanK)
    {
        registerOneRank();
        completeAndAttach();
        makeB(kK, kN, kK + 64);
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
        ASSERT_EQ(setGatherBuffer(gather.ptr), HIPBLAS_STATUS_SUCCESS);
        ASSERT_EQ(attach(HIPBLASLT_MATMUL_DESC_FUSED_PROLOGUE, prologue), HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(matmul(a.ptr, b.ptr, d.ptr), HIPBLAS_STATUS_INVALID_VALUE);
    }

    TEST_F(FusedA2APrologueDispatch_pre_checkin, DetachRestoresThePlainHeuristic)
    {
        hipblasLtMatmulAlgo_t plain;
        if(!firstAlgo(plain))
            GTEST_SKIP() << "no plain BF16 TN solution in the loaded library";

        registerOneRank();
        completeAndAttach();
        hipblasLtMatmulAlgo_t fused;
        if(!firstAlgo(fused))
            GTEST_SKIP() << "no A2AGemm solution in the loaded library";
        ASSERT_NE(memcmp(fused.data, plain.data, sizeof(plain.data)), 0);
        ASSERT_EQ(attach(HIPBLASLT_MATMUL_DESC_FUSED_PROLOGUE, nullptr), HIPBLAS_STATUS_SUCCESS);

        hipblasLtMatmulAlgo_t afterDetach;
        ASSERT_TRUE(firstAlgo(afterDetach));
        EXPECT_EQ(memcmp(afterDetach.data, plain.data, sizeof(plain.data)), 0);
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
}
