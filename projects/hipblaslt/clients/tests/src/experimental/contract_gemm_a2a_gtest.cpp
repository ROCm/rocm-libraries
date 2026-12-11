// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// CONTRACT TESTS for experimental feature GEMM_A2A.
//
// These tests define the promised behavior of the feature, as documented in
// hipblaslt-experimental-gemm-a2a.h. Adding a test is free. Changing or deleting one is a
// breaking change: tools/scripts/check_experimental_api.py fails the PR unless it also bumps
// HIPBLASLT_EXPERIMENTAL_GEMM_A2A, the feature's revision. The same goes for the helpers in
// contract_gemm_a2a_helpers.hpp.
//
// The argument, attach and communicator checks run on every architecture, so every CI lane
// checks most of the contract. The few tests that compare a fused algo with a plain one skip
// when the loaded library has no fused kernel for the problem.

#define ROCM_ENABLE_EXPERIMENTAL_APIS 1
#include "contract_gemm_a2a_helpers.hpp"

using namespace gemm_a2a_test;

using pre_checkin_gemm_a2a_contract_builder  = gemm_a2a_test::FusedA2ABuilder;
using pre_checkin_gemm_a2a_contract_attach   = gemm_a2a_test::FusedA2AAttach;
using pre_checkin_gemm_a2a_contract_comm     = gemm_a2a_test::FusedA2AComm;
using pre_checkin_gemm_a2a_contract_dispatch = gemm_a2a_test::FusedA2ADispatch;
using pre_checkin_gemm_a2a_contract_prologue = gemm_a2a_test::FusedA2APrologueDispatch;

namespace
{
    // Clang rejects these if the attributes fall outside the stable enum's range.
    constexpr hipblasLtMatmulDescAttributes_t kFusedAttributes[]
        = {HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_EPILOGUE,
           HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_PROLOGUE};

    constexpr bool isFusedAttribute(hipblasLtMatmulDescAttributes_t attr)
    {
        return attr == HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_EPILOGUE
               || attr == HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_PROLOGUE;
    }

    static_assert(isFusedAttribute(kFusedAttributes[0]) && isFusedAttribute(kFusedAttributes[1])
                      && !isFusedAttribute(HIPBLASLT_MATMUL_DESC_EPILOGUE),
                  "the fused attributes must be constant expressions of the stable enum");
}

TEST(pre_checkin_gemm_a2a_contract, CreateRejectsNullOut)
{
    EXPECT_EQ(hipblasLtExperimentalFusionCreate(nullptr), HIPBLAS_STATUS_INVALID_VALUE);
}

TEST(pre_checkin_gemm_a2a_contract, DestroyAcceptsNull)
{
    EXPECT_EQ(hipblasLtExperimentalFusionDestroy(nullptr), HIPBLAS_STATUS_SUCCESS);
}

TEST(pre_checkin_gemm_a2a_contract, AddRejectsNullDescriptor)
{
    EXPECT_EQ(hipblasLtExperimentalFusionAddEpilogue(
                  nullptr, HIPBLASLT_EXPERIMENTAL_FUSEABLE_EPILOGUE_A2A_PREFIX),
              HIPBLAS_STATUS_INVALID_VALUE);
}

TEST_F(pre_checkin_gemm_a2a_contract_builder, AddAcceptsAllToAll)
{
    EXPECT_EQ(addA2A(), HIPBLAS_STATUS_SUCCESS);
}

TEST_F(pre_checkin_gemm_a2a_contract_builder, AddRejectsUnrecognizedStage)
{
    EXPECT_EQ(hipblasLtExperimentalFusionAddEpilogue(
                  fused, static_cast<hipblasLtExperimentalFuseableEpilogue_t>(4242)),
              HIPBLAS_STATUS_INVALID_VALUE);
}

// The collective family holds one stage, so a second all-to-all is rejected
// at the call expressing the mistake rather than at launch.
TEST_F(pre_checkin_gemm_a2a_contract_builder, AddRejectsDuplicateAllToAll)
{
    ASSERT_EQ(addA2A(), HIPBLAS_STATUS_SUCCESS);
    EXPECT_EQ(addA2A(), HIPBLAS_STATUS_INVALID_VALUE);
}

TEST_F(pre_checkin_gemm_a2a_contract_builder, SetAttributeRejectsNullArguments)
{
    const int64_t am = 512;
    EXPECT_EQ(hipblasLtExperimentalFusionSetAttribute(
                  nullptr, HIPBLASLT_EXPERIMENTAL_FUSION_A2A_EXTENT, &am, sizeof(am)),
              HIPBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(hipblasLtExperimentalFusionSetAttribute(
                  fused, HIPBLASLT_EXPERIMENTAL_FUSION_A2A_EXTENT, nullptr, sizeof(am)),
              HIPBLAS_STATUS_INVALID_VALUE);
}

TEST_F(pre_checkin_gemm_a2a_contract_builder, SetAttributeRejectsUnknownAttribute)
{
    const int64_t value = 1;
    EXPECT_EQ(hipblasLtExperimentalFusionSetAttribute(
                  fused,
                  static_cast<hipblasLtExperimentalFusionAttribute_t>(9999),
                  &value,
                  sizeof(value)),
              HIPBLAS_STATUS_INVALID_VALUE);
}

TEST_F(pre_checkin_gemm_a2a_contract_builder, ExtentMustBePositiveAndCorrectlySized)
{
    EXPECT_EQ(setExtent(512), HIPBLAS_STATUS_SUCCESS);
    EXPECT_EQ(setExtent(0), HIPBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(setExtent(-8), HIPBLAS_STATUS_INVALID_VALUE);

    const int32_t narrow = 512;
    EXPECT_EQ(hipblasLtExperimentalFusionSetAttribute(
                  fused, HIPBLASLT_EXPERIMENTAL_FUSION_A2A_EXTENT, &narrow, sizeof(narrow)),
              HIPBLAS_STATUS_INVALID_VALUE);
}

TEST_F(pre_checkin_gemm_a2a_contract_builder, CompletionModeAcceptsInKernelOnly)
{
    hipblasLtExperimentalA2ACompletionMode_t mode
        = HIPBLASLT_EXPERIMENTAL_A2A_COMPLETION_IN_KERNEL_FULL;
    EXPECT_EQ(hipblasLtExperimentalFusionSetAttribute(
                  fused, HIPBLASLT_EXPERIMENTAL_FUSION_A2A_COMPLETION_MODE, &mode, sizeof(mode)),
              HIPBLAS_STATUS_SUCCESS);

    // No other mode exists until the deferred mode ships.
    mode = static_cast<hipblasLtExperimentalA2ACompletionMode_t>(0);
    EXPECT_EQ(hipblasLtExperimentalFusionSetAttribute(
                  fused, HIPBLASLT_EXPERIMENTAL_FUSION_A2A_COMPLETION_MODE, &mode, sizeof(mode)),
              HIPBLAS_STATUS_INVALID_VALUE);
}

TEST_F(pre_checkin_gemm_a2a_contract_builder, PerRankArraysAreSizedInWholeEntries)
{
    EXPECT_EQ(setRecvPtrs({reinterpret_cast<void*>(0x1000)}), HIPBLAS_STATUS_SUCCESS);
    EXPECT_EQ(setQueues({fakeQueue(0x2000)}), HIPBLAS_STATUS_SUCCESS);

    void* one = reinterpret_cast<void*>(0x1000);
    EXPECT_EQ(hipblasLtExperimentalFusionSetAttribute(
                  fused, HIPBLASLT_EXPERIMENTAL_FUSION_A2A_RECV_PTRS, &one, 0),
              HIPBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(hipblasLtExperimentalFusionSetAttribute(
                  fused, HIPBLASLT_EXPERIMENTAL_FUSION_A2A_RECV_PTRS, &one, sizeof(void*) + 1),
              HIPBLAS_STATUS_INVALID_VALUE);
}

TEST_F(pre_checkin_gemm_a2a_contract_builder, PerRankArraysAreBoundedByTheMaximumWorld)
{
    const std::vector<void*> tooMany(HIPBLASLT_EXPERIMENTAL_DEVICE_COMM_MAX_WORLD + 1,
                                     reinterpret_cast<void*>(0x1000));
    EXPECT_EQ(setRecvPtrs(tooMany), HIPBLAS_STATUS_INVALID_VALUE);

    const std::vector<hipblasLtExperimentalSdmaQueue_t> tooManyQueues(
        HIPBLASLT_EXPERIMENTAL_DEVICE_COMM_MAX_WORLD + 1, fakeQueue(0x2000));
    EXPECT_EQ(setQueues(tooManyQueues), HIPBLAS_STATUS_INVALID_VALUE);
}

TEST(pre_checkin_gemm_a2a_contract, PrologueAddRejectsNullDescriptor)
{
    EXPECT_EQ(hipblasLtExperimentalFusionAddPrologue(
                  nullptr, HIPBLASLT_EXPERIMENTAL_FUSEABLE_PROLOGUE_A2A_PREFIX),
              HIPBLAS_STATUS_INVALID_VALUE);
}

TEST_F(pre_checkin_gemm_a2a_contract_builder, PrologueAddAcceptsAllToAll)
{
    EXPECT_EQ(addPrologue(), HIPBLAS_STATUS_SUCCESS);
}

TEST_F(pre_checkin_gemm_a2a_contract_builder, PrologueAddRejectsUnrecognizedStage)
{
    EXPECT_EQ(hipblasLtExperimentalFusionAddPrologue(
                  fused, static_cast<hipblasLtExperimentalFuseablePrologue_t>(4242)),
              HIPBLAS_STATUS_INVALID_VALUE);
}

TEST_F(pre_checkin_gemm_a2a_contract_builder, PrologueAddRejectsDuplicateAllToAll)
{
    ASSERT_EQ(addPrologue(), HIPBLAS_STATUS_SUCCESS);
    EXPECT_EQ(addPrologue(), HIPBLAS_STATUS_INVALID_VALUE);
}

TEST_F(pre_checkin_gemm_a2a_contract_builder, PrologueDoesNotJoinAnEpilogue)
{
    ASSERT_EQ(addA2A(), HIPBLAS_STATUS_SUCCESS);
    EXPECT_EQ(addPrologue(), HIPBLAS_STATUS_INVALID_VALUE);
}

TEST_F(pre_checkin_gemm_a2a_contract_builder, EpilogueDoesNotJoinAPrologue)
{
    ASSERT_EQ(addPrologue(), HIPBLAS_STATUS_SUCCESS);
    EXPECT_EQ(addA2A(), HIPBLAS_STATUS_INVALID_VALUE);
}

TEST_F(pre_checkin_gemm_a2a_contract_builder, StageValuesAreRejectedOnTheOtherSide)
{
    static_assert(static_cast<int>(HIPBLASLT_EXPERIMENTAL_FUSEABLE_PROLOGUE_A2A_PREFIX)
                  != static_cast<int>(HIPBLASLT_EXPERIMENTAL_FUSEABLE_EPILOGUE_A2A_PREFIX));
    EXPECT_EQ(hipblasLtExperimentalFusionAddEpilogue(
                  fused,
                  static_cast<hipblasLtExperimentalFuseableEpilogue_t>(
                      HIPBLASLT_EXPERIMENTAL_FUSEABLE_PROLOGUE_A2A_PREFIX)),
              HIPBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(hipblasLtExperimentalFusionAddPrologue(
                  fused,
                  static_cast<hipblasLtExperimentalFuseablePrologue_t>(
                      HIPBLASLT_EXPERIMENTAL_FUSEABLE_EPILOGUE_A2A_PREFIX)),
              HIPBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(addA2A(), HIPBLAS_STATUS_SUCCESS);
}

TEST_F(pre_checkin_gemm_a2a_contract_builder, PeerBPtrsAreSizedAndBoundedLikeTheOtherPerRankArrays)
{
    EXPECT_EQ(setPeerBPtrs({reinterpret_cast<void*>(0x1000)}), HIPBLAS_STATUS_SUCCESS);

    void* one = reinterpret_cast<void*>(0x1000);
    EXPECT_EQ(hipblasLtExperimentalFusionSetAttribute(
                  fused, HIPBLASLT_EXPERIMENTAL_FUSION_A2A_PEER_B_PTRS, &one, 0),
              HIPBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(hipblasLtExperimentalFusionSetAttribute(
                  fused, HIPBLASLT_EXPERIMENTAL_FUSION_A2A_PEER_B_PTRS, &one, sizeof(void*) + 1),
              HIPBLAS_STATUS_INVALID_VALUE);

    const std::vector<void*> tooMany(HIPBLASLT_EXPERIMENTAL_DEVICE_COMM_MAX_WORLD + 1,
                                     reinterpret_cast<void*>(0x1000));
    EXPECT_EQ(setPeerBPtrs(tooMany), HIPBLAS_STATUS_INVALID_VALUE);
}

TEST_F(pre_checkin_gemm_a2a_contract_builder, StagingBufferMustBe128ByteAligned)
{
    EXPECT_EQ(setStagingBuffer(0x1000), HIPBLAS_STATUS_SUCCESS);
    EXPECT_EQ(setStagingBuffer(0x1080), HIPBLAS_STATUS_SUCCESS);
    EXPECT_EQ(setStagingBuffer(0x1040), HIPBLAS_STATUS_INVALID_VALUE);

    void* buffer = reinterpret_cast<void*>(0x1000);
    EXPECT_EQ(hipblasLtExperimentalFusionSetAttribute(
                  fused, HIPBLASLT_EXPERIMENTAL_FUSION_A2A_STAGING_BUFFER, &buffer, 4),
              HIPBLAS_STATUS_INVALID_VALUE);
}

TEST_F(pre_checkin_gemm_a2a_contract_attach, CompleteDescriptorAttaches)
{
    completeForOneRank();
    EXPECT_EQ(attach(), HIPBLAS_STATUS_SUCCESS);
}

TEST_F(pre_checkin_gemm_a2a_contract_attach, AttachedDescriptorReadsBack)
{
    completeForOneRank();
    ASSERT_EQ(attach(), HIPBLAS_STATUS_SUCCESS);

    hipblasLtExperimentalFusionDescriptor_t readBack = nullptr;
    size_t                                  written  = 0;
    EXPECT_EQ(hipblasLtMatmulDescGetAttribute(matmulDesc,
                                              HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_EPILOGUE,
                                              &readBack,
                                              sizeof(readBack),
                                              &written),
              HIPBLAS_STATUS_SUCCESS);
    EXPECT_EQ(written, sizeof(readBack));
    EXPECT_EQ(readBack, fused);
}

TEST(pre_checkin_gemm_a2a_contract, AttachedPrologueReadsBackAndDetaches)
{
    hipblasLtMatmulDesc_t                   matmulDesc = nullptr;
    hipblasLtExperimentalFusionDescriptor_t prologue   = nullptr;
    ASSERT_EQ(hipblasLtMatmulDescCreate(&matmulDesc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
              HIPBLAS_STATUS_SUCCESS);
    ASSERT_EQ(hipblasLtExperimentalFusionCreate(&prologue), HIPBLAS_STATUS_SUCCESS);
    ASSERT_EQ(hipblasLtExperimentalFusionAddPrologue(
                  prologue, HIPBLASLT_EXPERIMENTAL_FUSEABLE_PROLOGUE_A2A_PREFIX),
              HIPBLAS_STATUS_SUCCESS);

    EXPECT_EQ(hipblasLtMatmulDescSetAttribute(matmulDesc,
                                              HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_PROLOGUE,
                                              &prologue,
                                              sizeof(prologue)),
              HIPBLAS_STATUS_SUCCESS);

    hipblasLtExperimentalFusionDescriptor_t readBack = nullptr;
    size_t                                  written  = 0;
    EXPECT_EQ(hipblasLtMatmulDescGetAttribute(matmulDesc,
                                              HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_PROLOGUE,
                                              &readBack,
                                              sizeof(readBack),
                                              &written),
              HIPBLAS_STATUS_SUCCESS);
    EXPECT_EQ(written, sizeof(readBack));
    EXPECT_EQ(readBack, prologue);

    hipblasLtExperimentalFusionDescriptor_t none = nullptr;
    EXPECT_EQ(
        hipblasLtMatmulDescSetAttribute(
            matmulDesc, HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_PROLOGUE, &none, sizeof(none)),
        HIPBLAS_STATUS_SUCCESS);
    EXPECT_EQ(hipblasLtMatmulDescGetAttribute(matmulDesc,
                                              HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_PROLOGUE,
                                              &readBack,
                                              sizeof(readBack),
                                              &written),
              HIPBLAS_STATUS_SUCCESS);
    EXPECT_EQ(readBack, nullptr);

    EXPECT_EQ(hipblasLtExperimentalFusionDestroy(prologue), HIPBLAS_STATUS_SUCCESS);
    EXPECT_EQ(hipblasLtMatmulDescDestroy(matmulDesc), HIPBLAS_STATUS_SUCCESS);
}

// Loads each attribute from a variable, so the enum sanitizer checks it.
TEST_F(pre_checkin_gemm_a2a_contract_attach, BothStagesAttachAndReadBackFromAStoredAttribute)
{
    completeForOneRank();
    hipblasLtExperimentalFusionDescriptor_t prologue = nullptr;
    ASSERT_EQ(hipblasLtExperimentalFusionCreate(&prologue), HIPBLAS_STATUS_SUCCESS);
    ASSERT_EQ(hipblasLtExperimentalFusionAddPrologue(
                  prologue, HIPBLASLT_EXPERIMENTAL_FUSEABLE_PROLOGUE_A2A_PREFIX),
              HIPBLAS_STATUS_SUCCESS);

    const struct
    {
        hipblasLtMatmulDescAttributes_t         attr;
        hipblasLtExperimentalFusionDescriptor_t stage;
    } stages[] = {{kFusedAttributes[0], fused}, {kFusedAttributes[1], prologue}};

    for(const auto& s : stages)
    {
        hipblasLtMatmulDesc_t desc = nullptr;
        ASSERT_EQ(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(hipblasLtMatmulDescSetAttribute(desc, s.attr, &s.stage, sizeof(s.stage)),
                  HIPBLAS_STATUS_SUCCESS);

        hipblasLtExperimentalFusionDescriptor_t readBack = nullptr;
        size_t                                  written  = 0;
        EXPECT_EQ(
            hipblasLtMatmulDescGetAttribute(desc, s.attr, &readBack, sizeof(readBack), &written),
            HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(written, sizeof(readBack));
        EXPECT_EQ(readBack, s.stage);
        EXPECT_EQ(hipblasLtMatmulDescDestroy(desc), HIPBLAS_STATUS_SUCCESS);
    }

    EXPECT_EQ(hipblasLtExperimentalFusionDestroy(prologue), HIPBLAS_STATUS_SUCCESS);
}

TEST(pre_checkin_gemm_a2a_contract, FlagBytesRejectsZeroChannelsAndNullOut)
{
    size_t bytes = 0;
    EXPECT_EQ(hipblasLtExperimentalDeviceCommFlagBytes(0, &bytes), HIPBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(hipblasLtExperimentalDeviceCommFlagBytes(1, nullptr), HIPBLAS_STATUS_INVALID_VALUE);
}

// Channel c's block sits at c * one block, so a region aligned to the public
// constant keeps every channel aligned only if the block size is a multiple of it.
TEST(pre_checkin_gemm_a2a_contract, FlagBytesScaleWithChannelsInAlignedBlocks)
{
    size_t one = 0, four = 0;
    ASSERT_EQ(hipblasLtExperimentalDeviceCommFlagBytes(1, &one), HIPBLAS_STATUS_SUCCESS);
    ASSERT_EQ(hipblasLtExperimentalDeviceCommFlagBytes(4, &four), HIPBLAS_STATUS_SUCCESS);
    EXPECT_GT(one, 0u);
    EXPECT_EQ(four, 4 * one);
    EXPECT_EQ(one % HIPBLASLT_EXPERIMENTAL_DEVICE_COMM_FLAG_ALIGNMENT, 0u);
}

TEST_F(pre_checkin_gemm_a2a_contract_comm, RejectsInvalidRankAndWorld)
{
    void* const one[1] = {flags.ptr};
    EXPECT_EQ(hipblasLtExperimentalSetDeviceComm_v2(handle, 1, 1, 1, one, nullptr),
              HIPBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(hipblasLtExperimentalSetDeviceComm_v2(handle, 0, 0, 1, one, nullptr),
              HIPBLAS_STATUS_INVALID_VALUE);
    const std::vector<void*> tooMany(HIPBLASLT_EXPERIMENTAL_DEVICE_COMM_MAX_WORLD + 1, flags.ptr);
    EXPECT_EQ(
        hipblasLtExperimentalSetDeviceComm_v2(handle,
                                              0,
                                              HIPBLASLT_EXPERIMENTAL_DEVICE_COMM_MAX_WORLD + 1,
                                              1,
                                              tooMany.data(),
                                              nullptr),
        HIPBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(hipblasLtExperimentalSetDeviceComm_v2(handle, 0, 1, 0, one, nullptr),
              HIPBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(hipblasLtExperimentalSetDeviceComm_v2(handle, 0, 1, 1, nullptr, nullptr),
              HIPBLAS_STATUS_INVALID_VALUE);
}

TEST(pre_checkin_gemm_a2a_contract, SetDeviceCommRejectsNullHandle)
{
    void* const one[1]
        = {reinterpret_cast<void*>(HIPBLASLT_EXPERIMENTAL_DEVICE_COMM_FLAG_ALIGNMENT)};
    EXPECT_EQ(hipblasLtExperimentalSetDeviceComm_v2(nullptr, 0, 1, 1, one, nullptr),
              HIPBLAS_STATUS_NOT_INITIALIZED);
}

TEST_F(pre_checkin_gemm_a2a_contract_comm, RegistersOnceAndOnlyOnce)
{
    void* const one[1] = {flags.ptr};
    ASSERT_EQ(hipblasLtExperimentalSetDeviceComm_v2(handle, 0, 1, 1, one, nullptr),
              HIPBLAS_STATUS_SUCCESS);
    // A second call fails whether or not its arguments match, which is what
    // makes world immutable.
    EXPECT_EQ(hipblasLtExperimentalSetDeviceComm_v2(handle, 0, 1, 1, one, nullptr),
              HIPBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(hipblasLtExperimentalSetDeviceComm_v2(handle, 0, 1, 4, one, nullptr),
              HIPBLAS_STATUS_INVALID_VALUE);
}

// Every entry is checked, the peer's as well as this rank's own, and a
// rejected call leaves nothing registered.
TEST_F(pre_checkin_gemm_a2a_contract_comm, RejectsNullOrMisalignedEntries)
{
    char* const base = static_cast<char*>(flags.ptr);

    void* const nullPeer[2] = {base, nullptr};
    EXPECT_EQ(hipblasLtExperimentalSetDeviceComm_v2(handle, 0, 2, 1, nullPeer, nullptr),
              HIPBLAS_STATUS_INVALID_VALUE);

    void* const misalignedOwn[2] = {base + 8, base};
    EXPECT_EQ(hipblasLtExperimentalSetDeviceComm_v2(handle, 0, 2, 1, misalignedOwn, nullptr),
              HIPBLAS_STATUS_INVALID_VALUE);

    void* const misalignedPeer[2]
        = {base, base + HIPBLASLT_EXPERIMENTAL_DEVICE_COMM_FLAG_ALIGNMENT / 2};
    EXPECT_EQ(hipblasLtExperimentalSetDeviceComm_v2(handle, 0, 2, 1, misalignedPeer, nullptr),
              HIPBLAS_STATUS_INVALID_VALUE);

    void* const one[1] = {base};
    EXPECT_EQ(hipblasLtExperimentalSetDeviceComm_v2(handle, 0, 1, 1, one, nullptr),
              HIPBLAS_STATUS_SUCCESS);
}

// Only this rank's own entry can be inspected, so a peer entry that is not device memory
// on this device still registers.
TEST_F(pre_checkin_gemm_a2a_contract_comm, RejectsOwnEntryNotOnThisDevice)
{
    alignas(HIPBLASLT_EXPERIMENTAL_DEVICE_COMM_FLAG_ALIGNMENT) static char
        host[HIPBLASLT_EXPERIMENTAL_DEVICE_COMM_FLAG_ALIGNMENT];

    void* const hostOwn[2] = {host, flags.ptr};
    EXPECT_EQ(hipblasLtExperimentalSetDeviceComm_v2(handle, 0, 2, 1, hostOwn, nullptr),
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
        EXPECT_EQ(hipblasLtExperimentalSetDeviceComm_v2(handle, 0, 1, 1, otherOwn, nullptr),
                  HIPBLAS_STATUS_INVALID_VALUE);
    }

    void* const hostPeer[2] = {flags.ptr, host};
    EXPECT_EQ(hipblasLtExperimentalSetDeviceComm_v2(handle, 0, 2, 1, hostPeer, nullptr),
              HIPBLAS_STATUS_SUCCESS);
}

TEST_F(pre_checkin_gemm_a2a_contract_comm, MultipleChannelsRegister)
{
    void* const one[1] = {flags.ptr};
    EXPECT_EQ(hipblasLtExperimentalSetDeviceComm_v2(handle, 0, 1, 4, one, nullptr),
              HIPBLAS_STATUS_SUCCESS);
}

TEST_F(pre_checkin_gemm_a2a_contract_comm, RejectsPeerRelationsWithoutExactlyOneSelfAtRank)
{
    void* const                               two[2] = {flags.ptr, flags.ptr};
    const hipblasLtExperimentalPeerRelation_t noSelf[2]
        = {HIPBLASLT_EXPERIMENTAL_PEER_SAME_CARD, HIPBLASLT_EXPERIMENTAL_PEER_SAME_NODE};
    const hipblasLtExperimentalPeerRelation_t twoSelf[2]
        = {HIPBLASLT_EXPERIMENTAL_PEER_SELF, HIPBLASLT_EXPERIMENTAL_PEER_SELF};
    const hipblasLtExperimentalPeerRelation_t unknown[2]
        = {HIPBLASLT_EXPERIMENTAL_PEER_SELF, static_cast<hipblasLtExperimentalPeerRelation_t>(3)};
    const hipblasLtExperimentalPeerRelation_t valid[2]
        = {HIPBLASLT_EXPERIMENTAL_PEER_SELF, HIPBLASLT_EXPERIMENTAL_PEER_SAME_CARD};
    EXPECT_EQ(hipblasLtExperimentalSetDeviceComm_v2(handle, 0, 2, 1, two, noSelf),
              HIPBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(hipblasLtExperimentalSetDeviceComm_v2(handle, 0, 2, 1, two, twoSelf),
              HIPBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(hipblasLtExperimentalSetDeviceComm_v2(handle, 0, 2, 1, two, unknown),
              HIPBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(hipblasLtExperimentalSetDeviceComm_v2(handle, 1, 2, 1, two, valid),
              HIPBLAS_STATUS_INVALID_VALUE);
    EXPECT_EQ(hipblasLtExperimentalSetDeviceComm_v2(handle, 0, 2, 1, two, valid),
              HIPBLAS_STATUS_SUCCESS);
}

// Two handles, each a rank owning one region, register against the same pair
// of addresses. The handles only borrow the regions, so destroying them
// leaves both regions to the caller, which frees them afterwards.
TEST(pre_checkin_gemm_a2a_contract, TwoRanksOneDeviceRegister)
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
        EXPECT_EQ(hipblasLtExperimentalSetDeviceComm_v2(handle, r, kWorld, 1, peers, nullptr),
                  HIPBLAS_STATUS_SUCCESS)
            << "rank " << r;
        EXPECT_EQ(hipblasLtDestroy(handle), HIPBLAS_STATUS_SUCCESS);
    }
}

TEST_F(pre_checkin_gemm_a2a_contract_dispatch, DetachRestoresThePlainHeuristic)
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

TEST_F(pre_checkin_gemm_a2a_contract_dispatch, RejectsMissingExtent)
{
    registerOneRank();
    void* recv = reinterpret_cast<void*>(0x1000);
    ASSERT_EQ(hipblasLtExperimentalFusionSetAttribute(
                  fused, HIPBLASLT_EXPERIMENTAL_FUSION_A2A_RECV_PTRS, &recv, sizeof(recv)),
              HIPBLAS_STATUS_SUCCESS);
    hipblasLtExperimentalSdmaQueue_t queue = fakeQueue(0x2000);
    ASSERT_EQ(hipblasLtExperimentalFusionSetAttribute(
                  fused, HIPBLASLT_EXPERIMENTAL_FUSION_A2A_SDMA_QUEUES, &queue, sizeof(queue)),
              HIPBLAS_STATUS_SUCCESS);
    ASSERT_EQ(
        hipblasLtMatmulDescSetAttribute(
            matmulDesc, HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_EPILOGUE, &fused, sizeof(fused)),
        HIPBLAS_STATUS_SUCCESS);
    makeD();

    EXPECT_EQ(heuristic(), HIPBLAS_STATUS_INVALID_VALUE);
}

// One entry, matching world, so the length check is not what rejects these two.
TEST_F(pre_checkin_gemm_a2a_contract_dispatch, RejectsNullPeerEntry)
{
    registerOneRank();
    completeAndAttach();
    makeD();

    void* recv = nullptr;
    ASSERT_EQ(hipblasLtExperimentalFusionSetAttribute(
                  fused, HIPBLASLT_EXPERIMENTAL_FUSION_A2A_RECV_PTRS, &recv, sizeof(recv)),
              HIPBLAS_STATUS_SUCCESS);

    EXPECT_EQ(heuristic(), HIPBLAS_STATUS_INVALID_VALUE);
}

TEST_F(pre_checkin_gemm_a2a_contract_dispatch, RejectsIncompleteQueueEntry)
{
    registerOneRank();
    completeAndAttach();
    makeD();

    hipblasLtExperimentalSdmaQueue_t queue = fakeQueue(0x2000);
    queue.doorbell                         = nullptr;
    ASSERT_EQ(hipblasLtExperimentalFusionSetAttribute(
                  fused, HIPBLASLT_EXPERIMENTAL_FUSION_A2A_SDMA_QUEUES, &queue, sizeof(queue)),
              HIPBLAS_STATUS_SUCCESS);

    EXPECT_EQ(heuristic(), HIPBLAS_STATUS_INVALID_VALUE);
}

TEST_F(pre_checkin_gemm_a2a_contract_dispatch, EmptyQueueEntryIsADirectRankOnGfx1250Only)
{
    const hipblasLtExperimentalPeerRelation_t self = HIPBLASLT_EXPERIMENTAL_PEER_SELF;
    transposeA();
    registerOneRank(&self);
    completeAndAttach();
    makeD();

    hipblasLtMatmulHeuristicResult_t result   = {};
    int                              returned = 0;
    ASSERT_EQ(heuristic(&result, &returned), HIPBLAS_STATUS_SUCCESS);
    if(returned == 0)
        GTEST_SKIP() << "no fused BF16 TN solution in the loaded library";

    const hipblasLtExperimentalSdmaQueue_t empty{};
    ASSERT_EQ(hipblasLtExperimentalFusionSetAttribute(
                  fused, HIPBLASLT_EXPERIMENTAL_FUSION_A2A_SDMA_QUEUES, &empty, sizeof(empty)),
              HIPBLAS_STATUS_SUCCESS);
    EXPECT_EQ(heuristic(&result, &returned),
              onGfx1250() ? HIPBLAS_STATUS_SUCCESS : HIPBLAS_STATUS_INVALID_VALUE);
}

TEST_F(pre_checkin_gemm_a2a_contract_dispatch, EmptyQueueEntryIsADirectRankWithoutPeerRelations)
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

    const hipblasLtExperimentalSdmaQueue_t empty{};
    ASSERT_EQ(hipblasLtExperimentalFusionSetAttribute(
                  fused, HIPBLASLT_EXPERIMENTAL_FUSION_A2A_SDMA_QUEUES, &empty, sizeof(empty)),
              HIPBLAS_STATUS_SUCCESS);
    EXPECT_EQ(heuristic(&result, &returned),
              onGfx1250() ? HIPBLAS_STATUS_SUCCESS : HIPBLAS_STATUS_INVALID_VALUE);
}

TEST_F(pre_checkin_gemm_a2a_contract_dispatch, RejectsMissingCommunicator)
{
    completeAndAttach();
    makeD();
    EXPECT_EQ(heuristic(), HIPBLAS_STATUS_INVALID_VALUE);
}

// The same guard runs at launch, so a caller that skipped the heuristic still
// learns about the missing communicator rather than dispatching a plain GEMM.
TEST_F(pre_checkin_gemm_a2a_contract_dispatch, MatmulRejectsMissingCommunicator)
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

TEST_F(pre_checkin_gemm_a2a_contract_dispatch, RejectsChannelOutsideTheCommunicator)
{
    registerOneRank();
    completeAndAttach();
    makeD();

    const uint32_t channel = 1; // the communicator was registered with one
    ASSERT_EQ(hipblasLtExperimentalFusionSetAttribute(
                  fused, HIPBLASLT_EXPERIMENTAL_FUSION_COMM_CHANNEL, &channel, sizeof(channel)),
              HIPBLAS_STATUS_SUCCESS);

    EXPECT_EQ(heuristic(), HIPBLAS_STATUS_INVALID_VALUE);
}

TEST_F(pre_checkin_gemm_a2a_contract_dispatch, RejectsPerRankArraysThatDoNotMatchWorld)
{
    registerOneRank();
    completeAndAttach();
    makeD();

    void* recv[2] = {reinterpret_cast<void*>(0x1000), reinterpret_cast<void*>(0x1100)};
    ASSERT_EQ(hipblasLtExperimentalFusionSetAttribute(
                  fused, HIPBLASLT_EXPERIMENTAL_FUSION_A2A_RECV_PTRS, recv, sizeof(recv)),
              HIPBLAS_STATUS_SUCCESS);
    hipblasLtExperimentalSdmaQueue_t queues[2] = {fakeQueue(0x2000), fakeQueue(0x3000)};
    ASSERT_EQ(hipblasLtExperimentalFusionSetAttribute(
                  fused, HIPBLASLT_EXPERIMENTAL_FUSION_A2A_SDMA_QUEUES, queues, sizeof(queues)),
              HIPBLAS_STATUS_SUCCESS);

    EXPECT_EQ(heuristic(), HIPBLAS_STATUS_INVALID_VALUE);
}

// Each array is compared against world on its own, so one of them being right
// does not excuse the other.
TEST_F(pre_checkin_gemm_a2a_contract_dispatch, RejectsOnePerRankArrayThatDoesNotMatchWorld)
{
    registerOneRank();
    completeAndAttach();
    makeD();

    void* recv[2] = {reinterpret_cast<void*>(0x1000), reinterpret_cast<void*>(0x1100)};
    ASSERT_EQ(hipblasLtExperimentalFusionSetAttribute(
                  fused, HIPBLASLT_EXPERIMENTAL_FUSION_A2A_RECV_PTRS, recv, sizeof(recv)),
              HIPBLAS_STATUS_SUCCESS);

    EXPECT_EQ(heuristic(), HIPBLAS_STATUS_INVALID_VALUE);
}

TEST_F(pre_checkin_gemm_a2a_contract_dispatch, RejectsExtentExceedingD)
{
    registerOneRank();
    completeAndAttach(kM * 2);
    makeD();
    EXPECT_EQ(heuristic(), HIPBLAS_STATUS_INVALID_VALUE);
}

TEST_F(pre_checkin_gemm_a2a_contract_dispatch, RejectsStridedFeatureAxis)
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

TEST_F(pre_checkin_gemm_a2a_contract_prologue, CompleteDescriptorPassesTheHeuristicGate)
{
    registerOneRank();
    completeAndAttach();
    EXPECT_EQ(heuristic(), HIPBLAS_STATUS_SUCCESS);
}

TEST_F(pre_checkin_gemm_a2a_contract_prologue, ExtentEqualToKIsAccepted)
{
    registerOneRank();
    completeAndAttach();
    ASSERT_EQ(setExtent(kK), HIPBLAS_STATUS_SUCCESS);
    EXPECT_EQ(heuristic(), HIPBLAS_STATUS_SUCCESS);
}

TEST_F(pre_checkin_gemm_a2a_contract_prologue, ExtentOtherThanKIsRejected)
{
    registerOneRank();
    completeAndAttach();
    ASSERT_EQ(setExtent(kK / 2), HIPBLAS_STATUS_SUCCESS);
    EXPECT_EQ(heuristic(), HIPBLAS_STATUS_INVALID_VALUE);
}

TEST_F(pre_checkin_gemm_a2a_contract_prologue, MissingQueuesReturnNoAlgo)
{
    registerOneRank();
    ASSERT_EQ(setPeerBPtrs({reinterpret_cast<void*>(0x100000)}), HIPBLAS_STATUS_SUCCESS);
    ASSERT_EQ(setStagingBuffer(reinterpret_cast<void*>(0x200000)), HIPBLAS_STATUS_SUCCESS);
    ASSERT_EQ(attach(HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_PROLOGUE, prologue),
              HIPBLAS_STATUS_SUCCESS);

    int returned = -1;
    EXPECT_EQ(heuristic(&returned), HIPBLAS_STATUS_SUCCESS);
    EXPECT_EQ(returned, 0);
}

TEST_F(pre_checkin_gemm_a2a_contract_prologue, OwnQueueEntryMayBeEmpty)
{
    registerOneRank();
    completeAndAttach();
    ASSERT_EQ(setQueues({hipblasLtExperimentalSdmaQueue_t{}}), HIPBLAS_STATUS_SUCCESS);
    EXPECT_EQ(heuristic(), HIPBLAS_STATUS_SUCCESS);
}

TEST_F(pre_checkin_gemm_a2a_contract_prologue, RejectsQueuesThatDoNotMatchWorld)
{
    registerOneRank();
    completeAndAttach();
    ASSERT_EQ(setQueues({fakeQueue(0x2000), fakeQueue(0x3000)}), HIPBLAS_STATUS_SUCCESS);
    EXPECT_EQ(heuristic(), HIPBLAS_STATUS_INVALID_VALUE);
}

TEST_F(pre_checkin_gemm_a2a_contract_prologue, RejectsPeerBPtrsThatDoNotMatchWorld)
{
    registerOneRank();
    ASSERT_EQ(setStagingBuffer(reinterpret_cast<void*>(0x200000)), HIPBLAS_STATUS_SUCCESS);
    ASSERT_EQ(setQueues({fakeQueue(0x2000)}), HIPBLAS_STATUS_SUCCESS);
    ASSERT_EQ(attach(HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_PROLOGUE, prologue),
              HIPBLAS_STATUS_SUCCESS);
    EXPECT_EQ(heuristic(), HIPBLAS_STATUS_INVALID_VALUE);

    ASSERT_EQ(setPeerBPtrs({reinterpret_cast<void*>(0x100000), reinterpret_cast<void*>(0x110000)}),
              HIPBLAS_STATUS_SUCCESS);
    EXPECT_EQ(heuristic(), HIPBLAS_STATUS_INVALID_VALUE);
}

TEST_F(pre_checkin_gemm_a2a_contract_prologue, OwnPeerBEntryMayBeNull)
{
    registerOneRank();
    completeAndAttach();
    ASSERT_EQ(setPeerBPtrs({nullptr}), HIPBLAS_STATUS_SUCCESS);
    EXPECT_EQ(heuristic(), HIPBLAS_STATUS_SUCCESS);
}

TEST_F(pre_checkin_gemm_a2a_contract_prologue, RejectsMissingStagingBuffer)
{
    registerOneRank();
    ASSERT_EQ(setPeerBPtrs({reinterpret_cast<void*>(0x100000)}), HIPBLAS_STATUS_SUCCESS);
    ASSERT_EQ(setQueues({fakeQueue(0x2000)}), HIPBLAS_STATUS_SUCCESS);
    ASSERT_EQ(attach(HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_PROLOGUE, prologue),
              HIPBLAS_STATUS_SUCCESS);
    EXPECT_EQ(heuristic(), HIPBLAS_STATUS_INVALID_VALUE);
}

TEST_F(pre_checkin_gemm_a2a_contract_prologue, RejectsStagingKeepOnOneRank)
{
    registerOneRank();
    completeAndAttach();
    for(const uint32_t keep : {1u, 0u})
    {
        ASSERT_EQ(hipblasLtExperimentalFusionSetAttribute(
                      prologue, HIPBLASLT_EXPERIMENTAL_FUSION_A2A_STAGING_KEEP, &keep, sizeof(keep)),
                  HIPBLAS_STATUS_SUCCESS);
        EXPECT_EQ(heuristic(), keep ? HIPBLAS_STATUS_INVALID_VALUE : HIPBLAS_STATUS_SUCCESS)
            << "keep " << keep;
    }
}

TEST_F(pre_checkin_gemm_a2a_contract_prologue, StagingKeepNeedsAWholeWord)
{
    const uint16_t keep = 1;
    EXPECT_EQ(hipblasLtExperimentalFusionSetAttribute(
                  prologue, HIPBLASLT_EXPERIMENTAL_FUSION_A2A_STAGING_KEEP, &keep, sizeof(keep)),
              HIPBLAS_STATUS_INVALID_VALUE);
}

TEST_F(pre_checkin_gemm_a2a_contract_prologue, RejectsMissingCommunicator)
{
    completeAndAttach();
    EXPECT_EQ(heuristic(), HIPBLAS_STATUS_INVALID_VALUE);
}

TEST_F(pre_checkin_gemm_a2a_contract_prologue, RejectsChannelOutsideTheCommunicator)
{
    registerOneRank();
    completeAndAttach();
    const uint32_t channel = 1;
    ASSERT_EQ(hipblasLtExperimentalFusionSetAttribute(
                  prologue, HIPBLASLT_EXPERIMENTAL_FUSION_COMM_CHANNEL, &channel, sizeof(channel)),
              HIPBLAS_STATUS_SUCCESS);
    EXPECT_EQ(heuristic(), HIPBLAS_STATUS_INVALID_VALUE);
}

TEST_F(pre_checkin_gemm_a2a_contract_prologue, RejectsBothSidesAttached)
{
    registerOneRank();
    completeAndAttach();
    makeEpilogue();
    ASSERT_EQ(attach(HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_EPILOGUE, epilogue),
              HIPBLAS_STATUS_SUCCESS);
    EXPECT_EQ(heuristic(), HIPBLAS_STATUS_INVALID_VALUE);
}

TEST_F(pre_checkin_gemm_a2a_contract_prologue, RejectsAPrologueOnTheEpilogueAttribute)
{
    registerOneRank();
    completeAndAttach();
    ASSERT_EQ(attach(HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_PROLOGUE, nullptr),
              HIPBLAS_STATUS_SUCCESS);
    ASSERT_EQ(attach(HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_EPILOGUE, prologue),
              HIPBLAS_STATUS_SUCCESS);
    EXPECT_EQ(heuristic(), HIPBLAS_STATUS_INVALID_VALUE);
}

TEST_F(pre_checkin_gemm_a2a_contract_prologue, RejectsAnEpilogueOnThePrologueAttribute)
{
    registerOneRank();
    makeEpilogue();
    ASSERT_EQ(attach(HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_PROLOGUE, epilogue),
              HIPBLAS_STATUS_SUCCESS);
    EXPECT_EQ(heuristic(), HIPBLAS_STATUS_INVALID_VALUE);
}

TEST_F(pre_checkin_gemm_a2a_contract_prologue, MatmulRejectsAPrologueOnTheEpilogueAttribute)
{
    registerOneRank();
    DeviceBuffer a(kK * kM * 2), b(kK * kN * 2), d(kM * kN * 2), gather(kK * kN * 2);
    ASSERT_TRUE(a.ptr && b.ptr && d.ptr && gather.ptr);
    completeAndAttach(b.ptr, gather.ptr);
    ASSERT_EQ(attach(HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_PROLOGUE, nullptr),
              HIPBLAS_STATUS_SUCCESS);
    ASSERT_EQ(attach(HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_EPILOGUE, prologue),
              HIPBLAS_STATUS_SUCCESS);
    EXPECT_EQ(matmul(a.ptr, b.ptr, d.ptr), HIPBLAS_STATUS_INVALID_VALUE);
}

TEST_F(pre_checkin_gemm_a2a_contract_prologue, RejectsTransposedB)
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

TEST_F(pre_checkin_gemm_a2a_contract_prologue, RejectsLdbOtherThanK)
{
    registerOneRank();
    completeAndAttach();
    makeB(kK, kN, kK + 64);
    EXPECT_EQ(heuristic(), HIPBLAS_STATUS_INVALID_VALUE);
}

TEST_F(pre_checkin_gemm_a2a_contract_prologue, DetachRestoresThePlainHeuristic)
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
    ASSERT_EQ(attach(HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_PROLOGUE, nullptr),
              HIPBLAS_STATUS_SUCCESS);

    hipblasLtMatmulAlgo_t afterDetach;
    ASSERT_TRUE(firstAlgo(afterDetach));
    EXPECT_EQ(memcmp(afterDetach.data, plain.data, sizeof(plain.data)), 0);
}
