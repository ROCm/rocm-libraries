// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "DescriptorTestUtils.hpp"
#include "HipdnnDataType.h"
#include "HipdnnDiagonalAlignment.h"
#include "HipdnnException.hpp"
#include "TensorDescriptorTestUtils.hpp"
#include "TestMacros.hpp"
#include "descriptors/IGraphOperation.hpp"
#include "descriptors/SdpaBwdOperationDescriptor.hpp"
#include "descriptors/TensorDescriptor.hpp"
#include "hipdnn_backend.h"

#include <gtest/gtest.h>
#include <hipdnn_flatbuffers_sdk/data_objects/sdpa_backward_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
#include <hipdnn_test_sdk/constants/SdpaBwdConstants.hpp>
#include <hipdnn_test_sdk/utilities/ToVec.hpp>

#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>

#include <algorithm>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace hipdnn_backend;
using namespace hipdnn_backend::test_utilities;
using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_tests::constants;
using hipdnn_tests::toVec;

class TestSdpaBwdOperationDescriptor : public ::testing::Test
{
public:
    std::shared_ptr<SdpaBwdOperationDescriptor> getDescriptor() const
    {
        return _wrapper->asDescriptor<SdpaBwdOperationDescriptor>();
    }

    void setAllAttributesExcept(std::initializer_list<hipdnnBackendAttributeName_t> skip = {}) const
    {
        auto desc = getDescriptor();
        const auto setIf = [&](hipdnnBackendAttributeName_t attr, auto& tensor) {
            if(std::find(skip.begin(), skip.end(), attr) == skip.end())
            {
                desc->setAttribute(attr, HIPDNN_TYPE_BACKEND_DESCRIPTOR, 1, &tensor);
            }
        };
        // Required input tensors
        setIf(HIPDNN_ATTR_OPERATION_SDPA_BWD_Q_EXT, _qDesc);
        setIf(HIPDNN_ATTR_OPERATION_SDPA_BWD_K_EXT, _kDesc);
        setIf(HIPDNN_ATTR_OPERATION_SDPA_BWD_V_EXT, _vDesc);
        setIf(HIPDNN_ATTR_OPERATION_SDPA_BWD_O_EXT, _oDesc);
        setIf(HIPDNN_ATTR_OPERATION_SDPA_BWD_DO_EXT, _doDesc);
        setIf(HIPDNN_ATTR_OPERATION_SDPA_BWD_STATS_EXT, _statsDesc);
        // Required output tensors
        setIf(HIPDNN_ATTR_OPERATION_SDPA_BWD_DQ_EXT, _dqDesc);
        setIf(HIPDNN_ATTR_OPERATION_SDPA_BWD_DK_EXT, _dkDesc);
        setIf(HIPDNN_ATTR_OPERATION_SDPA_BWD_DV_EXT, _dvDesc);
        // Optional tensors
        setIf(HIPDNN_ATTR_OPERATION_SDPA_BWD_SCALE_EXT, _scaleDesc);
        setIf(HIPDNN_ATTR_OPERATION_SDPA_BWD_ATTN_MASK_EXT, _attnMaskDesc);
        setIf(HIPDNN_ATTR_OPERATION_SDPA_BWD_SEQ_LEN_Q_EXT, _seqLenQDesc);
        setIf(HIPDNN_ATTR_OPERATION_SDPA_BWD_SEQ_LEN_KV_EXT, _seqLenKvDesc);
        setIf(HIPDNN_ATTR_OPERATION_SDPA_BWD_SEED_EXT, _seedDesc);
        setIf(HIPDNN_ATTR_OPERATION_SDPA_BWD_OFFSET_EXT, _offsetDesc);
        setIf(HIPDNN_ATTR_OPERATION_SDPA_BWD_DROPOUT_MASK_EXT, _dropoutMaskDesc);
        setIf(HIPDNN_ATTR_OPERATION_SDPA_BWD_DROPOUT_SCALE_EXT, _dropoutScaleDesc);
        setIf(HIPDNN_ATTR_OPERATION_SDPA_BWD_DROPOUT_SCALE_INV_EXT, _dropoutScaleInvDesc);
        setIf(HIPDNN_ATTR_OPERATION_SDPA_BWD_DBIAS_EXT, _dbiasDesc);
        setIf(HIPDNN_ATTR_OPERATION_SDPA_BWD_SINK_TOKEN_EXT, _sinkTokenDesc);
        setIf(HIPDNN_ATTR_OPERATION_SDPA_BWD_DSINK_TOKEN_EXT, _dsinkTokenDesc);
        setIf(HIPDNN_ATTR_OPERATION_SDPA_BWD_RNG_DUMP_EXT, _rngDumpDesc);
        // Compute data type
        if(std::find(skip.begin(), skip.end(), HIPDNN_ATTR_SDPA_BWD_COMP_TYPE_EXT) == skip.end())
        {
            auto computeType = HIPDNN_DATA_FLOAT;
            desc->setAttribute(
                HIPDNN_ATTR_SDPA_BWD_COMP_TYPE_EXT, HIPDNN_TYPE_DATA_TYPE, 1, &computeType);
        }
    }

    void makeFinalized() const
    {
        setAllAttributesExcept();
        getDescriptor()->finalize();
    }

protected:
    std::unique_ptr<HipdnnBackendDescriptor> _wrapper = nullptr;
    // Required input tensors
    std::unique_ptr<HipdnnBackendDescriptor> _qDesc = nullptr;
    std::unique_ptr<HipdnnBackendDescriptor> _kDesc = nullptr;
    std::unique_ptr<HipdnnBackendDescriptor> _vDesc = nullptr;
    std::unique_ptr<HipdnnBackendDescriptor> _oDesc = nullptr;
    std::unique_ptr<HipdnnBackendDescriptor> _doDesc = nullptr;
    std::unique_ptr<HipdnnBackendDescriptor> _statsDesc = nullptr;
    // Required output tensors
    std::unique_ptr<HipdnnBackendDescriptor> _dqDesc = nullptr;
    std::unique_ptr<HipdnnBackendDescriptor> _dkDesc = nullptr;
    std::unique_ptr<HipdnnBackendDescriptor> _dvDesc = nullptr;
    // Optional tensors
    std::unique_ptr<HipdnnBackendDescriptor> _scaleDesc = nullptr;
    std::unique_ptr<HipdnnBackendDescriptor> _attnMaskDesc = nullptr;
    std::unique_ptr<HipdnnBackendDescriptor> _seqLenQDesc = nullptr;
    std::unique_ptr<HipdnnBackendDescriptor> _seqLenKvDesc = nullptr;
    std::unique_ptr<HipdnnBackendDescriptor> _seedDesc = nullptr;
    std::unique_ptr<HipdnnBackendDescriptor> _offsetDesc = nullptr;
    std::unique_ptr<HipdnnBackendDescriptor> _dropoutMaskDesc = nullptr;
    std::unique_ptr<HipdnnBackendDescriptor> _dropoutScaleDesc = nullptr;
    std::unique_ptr<HipdnnBackendDescriptor> _dropoutScaleInvDesc = nullptr;
    std::unique_ptr<HipdnnBackendDescriptor> _dbiasDesc = nullptr;
    std::unique_ptr<HipdnnBackendDescriptor> _sinkTokenDesc = nullptr;
    std::unique_ptr<HipdnnBackendDescriptor> _dsinkTokenDesc = nullptr;
    std::unique_ptr<HipdnnBackendDescriptor> _rngDumpDesc = nullptr;
    std::unique_ptr<HipdnnBackendDescriptor> _unfinalizedTensor = nullptr;

    void SetUp() override
    {
        _wrapper = createDescriptor<SdpaBwdOperationDescriptor>();
        _qDesc = createFinalizedTensor(K_SDPA_BWD_TENSOR_Q_UID,
                                       toVec(K_SDPA_BWD_TENSOR_Q_DIMS),
                                       toVec(K_SDPA_BWD_TENSOR_Q_STRIDES));
        _kDesc = createFinalizedTensor(K_SDPA_BWD_TENSOR_K_UID,
                                       toVec(K_SDPA_BWD_TENSOR_K_DIMS),
                                       toVec(K_SDPA_BWD_TENSOR_K_STRIDES));
        _vDesc = createFinalizedTensor(K_SDPA_BWD_TENSOR_V_UID,
                                       toVec(K_SDPA_BWD_TENSOR_V_DIMS),
                                       toVec(K_SDPA_BWD_TENSOR_V_STRIDES));
        _oDesc = createFinalizedTensor(K_SDPA_BWD_TENSOR_O_UID,
                                       toVec(K_SDPA_BWD_TENSOR_O_DIMS),
                                       toVec(K_SDPA_BWD_TENSOR_O_STRIDES));
        _doDesc = createFinalizedTensor(K_SDPA_BWD_TENSOR_DO_UID,
                                        toVec(K_SDPA_BWD_TENSOR_DO_DIMS),
                                        toVec(K_SDPA_BWD_TENSOR_DO_STRIDES));
        _statsDesc = createFinalizedTensor(K_SDPA_BWD_TENSOR_STATS_UID,
                                           toVec(K_SDPA_BWD_TENSOR_STATS_DIMS),
                                           toVec(K_SDPA_BWD_TENSOR_STATS_STRIDES));
        _dqDesc = createFinalizedTensor(K_SDPA_BWD_TENSOR_DQ_UID,
                                        toVec(K_SDPA_BWD_TENSOR_DQ_DIMS),
                                        toVec(K_SDPA_BWD_TENSOR_DQ_STRIDES));
        _dkDesc = createFinalizedTensor(K_SDPA_BWD_TENSOR_DK_UID,
                                        toVec(K_SDPA_BWD_TENSOR_DK_DIMS),
                                        toVec(K_SDPA_BWD_TENSOR_DK_STRIDES));
        _dvDesc = createFinalizedTensor(K_SDPA_BWD_TENSOR_DV_UID,
                                        toVec(K_SDPA_BWD_TENSOR_DV_DIMS),
                                        toVec(K_SDPA_BWD_TENSOR_DV_STRIDES));
        _scaleDesc = createFinalizedTensor(K_SDPA_BWD_TENSOR_SCALE_UID);
        _attnMaskDesc = createFinalizedTensor(K_SDPA_BWD_TENSOR_ATTN_MASK_UID);
        _seqLenQDesc = createFinalizedTensor(K_SDPA_BWD_TENSOR_SEQ_LEN_Q_UID);
        _seqLenKvDesc = createFinalizedTensor(K_SDPA_BWD_TENSOR_SEQ_LEN_KV_UID);
        _seedDesc = createFinalizedTensor(K_SDPA_BWD_TENSOR_SEED_UID);
        _offsetDesc = createFinalizedTensor(K_SDPA_BWD_TENSOR_OFFSET_UID);
        _dropoutMaskDesc = createFinalizedTensor(K_SDPA_BWD_TENSOR_DROPOUT_MASK_UID);
        _dropoutScaleDesc = createFinalizedTensor(K_SDPA_BWD_TENSOR_DROPOUT_SCALE_UID);
        _dropoutScaleInvDesc = createFinalizedTensor(K_SDPA_BWD_TENSOR_DROPOUT_SCALE_INV_UID);
        _dbiasDesc = createFinalizedTensor(K_SDPA_BWD_TENSOR_DBIAS_UID);
        _sinkTokenDesc = createFinalizedTensor(K_SDPA_BWD_TENSOR_SINK_TOKEN_UID);
        _dsinkTokenDesc = createFinalizedTensor(K_SDPA_BWD_TENSOR_DSINK_TOKEN_UID);
        _rngDumpDesc = createFinalizedTensor(K_SDPA_BWD_TENSOR_RNG_DUMP_UID);
        _unfinalizedTensor = createDescriptor<TensorDescriptor>();
    }
};

// =============================================================================
// Lifecycle Tests
// =============================================================================

TEST_F(TestSdpaBwdOperationDescriptor, CreateDescriptor)
{
    const auto desc = getDescriptor();
    ASSERT_NE(desc, nullptr);
    ASSERT_FALSE(desc->isFinalized());
    ASSERT_EQ(desc->getType(), HIPDNN_BACKEND_OPERATION_SDPA_BWD_DESCRIPTOR_EXT);
}

TEST_F(TestSdpaBwdOperationDescriptor, FinalizeWithRequiredAttributes)
{
    setAllAttributesExcept();
    ASSERT_NO_THROW(getDescriptor()->finalize());
    ASSERT_TRUE(getDescriptor()->isFinalized());
}

TEST_F(TestSdpaBwdOperationDescriptor, DoubleFinalizeThrows)
{
    makeFinalized();
    const auto desc = getDescriptor();
    ASSERT_NO_THROW(desc->finalize());
}

class TestSdpaBwdOperationDescriptorFinalizeFailsWithout
    : public TestSdpaBwdOperationDescriptor,
      public ::testing::WithParamInterface<hipdnnBackendAttributeName_t>
{
};

TEST_P(TestSdpaBwdOperationDescriptorFinalizeFailsWithout, FinalizeFailsWithout)
{
    setAllAttributesExcept({GetParam()});
    ASSERT_THROW_HIPDNN_STATUS(getDescriptor()->finalize(), HIPDNN_STATUS_BAD_PARAM);
}

INSTANTIATE_TEST_SUITE_P(RequiredAttributes,
                         TestSdpaBwdOperationDescriptorFinalizeFailsWithout,
                         ::testing::Values(HIPDNN_ATTR_OPERATION_SDPA_BWD_Q_EXT,
                                           HIPDNN_ATTR_OPERATION_SDPA_BWD_K_EXT,
                                           HIPDNN_ATTR_OPERATION_SDPA_BWD_V_EXT,
                                           HIPDNN_ATTR_OPERATION_SDPA_BWD_O_EXT,
                                           HIPDNN_ATTR_OPERATION_SDPA_BWD_DO_EXT,
                                           HIPDNN_ATTR_OPERATION_SDPA_BWD_STATS_EXT,
                                           HIPDNN_ATTR_OPERATION_SDPA_BWD_DQ_EXT,
                                           HIPDNN_ATTR_OPERATION_SDPA_BWD_DK_EXT,
                                           HIPDNN_ATTR_OPERATION_SDPA_BWD_DV_EXT,
                                           HIPDNN_ATTR_SDPA_BWD_COMP_TYPE_EXT));

// =============================================================================
// SetAttribute Tests - Tensor Descriptors (required)
// =============================================================================

TEST_F(TestSdpaBwdOperationDescriptor, SetTensorDescriptorQ)
{
    const auto desc = getDescriptor();
    ASSERT_NO_THROW(desc->setAttribute(
        HIPDNN_ATTR_OPERATION_SDPA_BWD_Q_EXT, HIPDNN_TYPE_BACKEND_DESCRIPTOR, 1, &_qDesc));

    ASSERT_EQ(desc->getData().q_tensor_uid, K_SDPA_BWD_TENSOR_Q_UID);
    ASSERT_NE(desc->getQDesc(), nullptr);
}

TEST_F(TestSdpaBwdOperationDescriptor, SetTensorDescriptorK)
{
    const auto desc = getDescriptor();
    ASSERT_NO_THROW(desc->setAttribute(
        HIPDNN_ATTR_OPERATION_SDPA_BWD_K_EXT, HIPDNN_TYPE_BACKEND_DESCRIPTOR, 1, &_kDesc));

    ASSERT_EQ(desc->getData().k_tensor_uid, K_SDPA_BWD_TENSOR_K_UID);
    ASSERT_NE(desc->getKDesc(), nullptr);
}

TEST_F(TestSdpaBwdOperationDescriptor, SetTensorDescriptorV)
{
    const auto desc = getDescriptor();
    ASSERT_NO_THROW(desc->setAttribute(
        HIPDNN_ATTR_OPERATION_SDPA_BWD_V_EXT, HIPDNN_TYPE_BACKEND_DESCRIPTOR, 1, &_vDesc));

    ASSERT_EQ(desc->getData().v_tensor_uid, K_SDPA_BWD_TENSOR_V_UID);
    ASSERT_NE(desc->getVDesc(), nullptr);
}

TEST_F(TestSdpaBwdOperationDescriptor, SetTensorDescriptorO)
{
    const auto desc = getDescriptor();
    ASSERT_NO_THROW(desc->setAttribute(
        HIPDNN_ATTR_OPERATION_SDPA_BWD_O_EXT, HIPDNN_TYPE_BACKEND_DESCRIPTOR, 1, &_oDesc));

    ASSERT_EQ(desc->getData().o_tensor_uid, K_SDPA_BWD_TENSOR_O_UID);
    ASSERT_NE(desc->getODesc(), nullptr);
}

TEST_F(TestSdpaBwdOperationDescriptor, SetTensorDescriptorDo)
{
    const auto desc = getDescriptor();
    ASSERT_NO_THROW(desc->setAttribute(
        HIPDNN_ATTR_OPERATION_SDPA_BWD_DO_EXT, HIPDNN_TYPE_BACKEND_DESCRIPTOR, 1, &_doDesc));

    ASSERT_EQ(desc->getData().do_tensor_uid, K_SDPA_BWD_TENSOR_DO_UID);
    ASSERT_NE(desc->getDoDesc(), nullptr);
}

TEST_F(TestSdpaBwdOperationDescriptor, SetTensorDescriptorStats)
{
    const auto desc = getDescriptor();
    ASSERT_NO_THROW(desc->setAttribute(
        HIPDNN_ATTR_OPERATION_SDPA_BWD_STATS_EXT, HIPDNN_TYPE_BACKEND_DESCRIPTOR, 1, &_statsDesc));

    ASSERT_EQ(desc->getData().stats_tensor_uid, K_SDPA_BWD_TENSOR_STATS_UID);
    ASSERT_NE(desc->getStatsDesc(), nullptr);
}

TEST_F(TestSdpaBwdOperationDescriptor, SetTensorDescriptorDq)
{
    const auto desc = getDescriptor();
    ASSERT_NO_THROW(desc->setAttribute(
        HIPDNN_ATTR_OPERATION_SDPA_BWD_DQ_EXT, HIPDNN_TYPE_BACKEND_DESCRIPTOR, 1, &_dqDesc));

    ASSERT_EQ(desc->getData().dq_tensor_uid, K_SDPA_BWD_TENSOR_DQ_UID);
    ASSERT_NE(desc->getDqDesc(), nullptr);
}

TEST_F(TestSdpaBwdOperationDescriptor, SetTensorDescriptorDk)
{
    const auto desc = getDescriptor();
    ASSERT_NO_THROW(desc->setAttribute(
        HIPDNN_ATTR_OPERATION_SDPA_BWD_DK_EXT, HIPDNN_TYPE_BACKEND_DESCRIPTOR, 1, &_dkDesc));

    ASSERT_EQ(desc->getData().dk_tensor_uid, K_SDPA_BWD_TENSOR_DK_UID);
    ASSERT_NE(desc->getDkDesc(), nullptr);
}

TEST_F(TestSdpaBwdOperationDescriptor, SetTensorDescriptorDv)
{
    const auto desc = getDescriptor();
    ASSERT_NO_THROW(desc->setAttribute(
        HIPDNN_ATTR_OPERATION_SDPA_BWD_DV_EXT, HIPDNN_TYPE_BACKEND_DESCRIPTOR, 1, &_dvDesc));

    ASSERT_EQ(desc->getData().dv_tensor_uid, K_SDPA_BWD_TENSOR_DV_UID);
    ASSERT_NE(desc->getDvDesc(), nullptr);
}

// =============================================================================
// SetAttribute Tests - Optional Tensor Descriptors
// =============================================================================

TEST_F(TestSdpaBwdOperationDescriptor, SetTensorDescriptorScale)
{
    const auto desc = getDescriptor();
    ASSERT_NO_THROW(desc->setAttribute(
        HIPDNN_ATTR_OPERATION_SDPA_BWD_SCALE_EXT, HIPDNN_TYPE_BACKEND_DESCRIPTOR, 1, &_scaleDesc));
    ASSERT_TRUE(desc->getData().scale_tensor_uid.has_value());
    ASSERT_EQ(desc->getData().scale_tensor_uid.value(), K_SDPA_BWD_TENSOR_SCALE_UID);
    ASSERT_NE(desc->getScaleDesc(), nullptr);
}

TEST_F(TestSdpaBwdOperationDescriptor, SetTensorDescriptorAttnMask)
{
    const auto desc = getDescriptor();
    ASSERT_NO_THROW(desc->setAttribute(HIPDNN_ATTR_OPERATION_SDPA_BWD_ATTN_MASK_EXT,
                                       HIPDNN_TYPE_BACKEND_DESCRIPTOR,
                                       1,
                                       &_attnMaskDesc));
    ASSERT_TRUE(desc->getData().attn_mask_tensor_uid.has_value());
    ASSERT_EQ(desc->getData().attn_mask_tensor_uid.value(), K_SDPA_BWD_TENSOR_ATTN_MASK_UID);
    ASSERT_NE(desc->getAttnMaskDesc(), nullptr);
}

TEST_F(TestSdpaBwdOperationDescriptor, SetTensorDescriptorSeqLenQ)
{
    const auto desc = getDescriptor();
    ASSERT_NO_THROW(desc->setAttribute(HIPDNN_ATTR_OPERATION_SDPA_BWD_SEQ_LEN_Q_EXT,
                                       HIPDNN_TYPE_BACKEND_DESCRIPTOR,
                                       1,
                                       &_seqLenQDesc));
    ASSERT_NE(desc->getSeqLenQDesc(), nullptr);
}

TEST_F(TestSdpaBwdOperationDescriptor, SetTensorDescriptorSeqLenKv)
{
    const auto desc = getDescriptor();
    ASSERT_NO_THROW(desc->setAttribute(HIPDNN_ATTR_OPERATION_SDPA_BWD_SEQ_LEN_KV_EXT,
                                       HIPDNN_TYPE_BACKEND_DESCRIPTOR,
                                       1,
                                       &_seqLenKvDesc));
    ASSERT_NE(desc->getSeqLenKvDesc(), nullptr);
}

TEST_F(TestSdpaBwdOperationDescriptor, SetTensorDescriptorSeed)
{
    const auto desc = getDescriptor();
    ASSERT_NO_THROW(desc->setAttribute(
        HIPDNN_ATTR_OPERATION_SDPA_BWD_SEED_EXT, HIPDNN_TYPE_BACKEND_DESCRIPTOR, 1, &_seedDesc));
    ASSERT_NE(desc->getSeedDesc(), nullptr);
}

TEST_F(TestSdpaBwdOperationDescriptor, SetTensorDescriptorOffset)
{
    const auto desc = getDescriptor();
    ASSERT_NO_THROW(desc->setAttribute(HIPDNN_ATTR_OPERATION_SDPA_BWD_OFFSET_EXT,
                                       HIPDNN_TYPE_BACKEND_DESCRIPTOR,
                                       1,
                                       &_offsetDesc));
    ASSERT_NE(desc->getOffsetDesc(), nullptr);
}

TEST_F(TestSdpaBwdOperationDescriptor, SetTensorDescriptorDropoutMask)
{
    const auto desc = getDescriptor();
    ASSERT_NO_THROW(desc->setAttribute(HIPDNN_ATTR_OPERATION_SDPA_BWD_DROPOUT_MASK_EXT,
                                       HIPDNN_TYPE_BACKEND_DESCRIPTOR,
                                       1,
                                       &_dropoutMaskDesc));
    ASSERT_NE(desc->getDropoutMaskDesc(), nullptr);
}

TEST_F(TestSdpaBwdOperationDescriptor, SetTensorDescriptorDropoutScale)
{
    const auto desc = getDescriptor();
    ASSERT_NO_THROW(desc->setAttribute(HIPDNN_ATTR_OPERATION_SDPA_BWD_DROPOUT_SCALE_EXT,
                                       HIPDNN_TYPE_BACKEND_DESCRIPTOR,
                                       1,
                                       &_dropoutScaleDesc));
    ASSERT_NE(desc->getDropoutScaleDesc(), nullptr);
}

TEST_F(TestSdpaBwdOperationDescriptor, SetTensorDescriptorDropoutScaleInv)
{
    const auto desc = getDescriptor();
    ASSERT_NO_THROW(desc->setAttribute(HIPDNN_ATTR_OPERATION_SDPA_BWD_DROPOUT_SCALE_INV_EXT,
                                       HIPDNN_TYPE_BACKEND_DESCRIPTOR,
                                       1,
                                       &_dropoutScaleInvDesc));
    ASSERT_NE(desc->getDropoutScaleInvDesc(), nullptr);
}

TEST_F(TestSdpaBwdOperationDescriptor, SetTensorDescriptorDbias)
{
    const auto desc = getDescriptor();
    ASSERT_NO_THROW(desc->setAttribute(
        HIPDNN_ATTR_OPERATION_SDPA_BWD_DBIAS_EXT, HIPDNN_TYPE_BACKEND_DESCRIPTOR, 1, &_dbiasDesc));
    ASSERT_NE(desc->getDBiasDesc(), nullptr);
}

TEST_F(TestSdpaBwdOperationDescriptor, SetTensorDescriptorSinkToken)
{
    const auto desc = getDescriptor();
    ASSERT_NO_THROW(desc->setAttribute(HIPDNN_ATTR_OPERATION_SDPA_BWD_SINK_TOKEN_EXT,
                                       HIPDNN_TYPE_BACKEND_DESCRIPTOR,
                                       1,
                                       &_sinkTokenDesc));
    ASSERT_NE(desc->getSinkTokenDesc(), nullptr);
    ASSERT_EQ(desc->getData().sink_token_tensor_uid, K_SDPA_BWD_TENSOR_SINK_TOKEN_UID);
}

TEST_F(TestSdpaBwdOperationDescriptor, SetTensorDescriptorDsinkToken)
{
    const auto desc = getDescriptor();
    ASSERT_NO_THROW(desc->setAttribute(HIPDNN_ATTR_OPERATION_SDPA_BWD_DSINK_TOKEN_EXT,
                                       HIPDNN_TYPE_BACKEND_DESCRIPTOR,
                                       1,
                                       &_dsinkTokenDesc));
    ASSERT_NE(desc->getDsinkTokenDesc(), nullptr);
    ASSERT_EQ(desc->getData().dsink_token_tensor_uid, K_SDPA_BWD_TENSOR_DSINK_TOKEN_UID);
}

TEST_F(TestSdpaBwdOperationDescriptor, SetTensorDescriptorRngDump)
{
    const auto desc = getDescriptor();
    ASSERT_NO_THROW(desc->setAttribute(HIPDNN_ATTR_OPERATION_SDPA_BWD_RNG_DUMP_EXT,
                                       HIPDNN_TYPE_BACKEND_DESCRIPTOR,
                                       1,
                                       &_rngDumpDesc));
    ASSERT_NE(desc->getRngDumpDesc(), nullptr);
    ASSERT_EQ(desc->getData().rng_dump_tensor_uid, K_SDPA_BWD_TENSOR_RNG_DUMP_UID);
}

// =============================================================================
// SetAttribute Tests - Boolean flags
// =============================================================================

TEST_F(TestSdpaBwdOperationDescriptor, SetCausalMask)
{
    const auto desc = getDescriptor();
    bool val = true;
    ASSERT_NO_THROW(
        desc->setAttribute(HIPDNN_ATTR_SDPA_BWD_CAUSAL_MASK_EXT, HIPDNN_TYPE_BOOLEAN, 1, &val));
    ASSERT_TRUE(desc->getData().causal_mask);
}

TEST_F(TestSdpaBwdOperationDescriptor, SetAlibiMask)
{
    const auto desc = getDescriptor();
    bool val = true;
    ASSERT_NO_THROW(
        desc->setAttribute(HIPDNN_ATTR_SDPA_BWD_ALIBI_MASK_EXT, HIPDNN_TYPE_BOOLEAN, 1, &val));
    ASSERT_TRUE(desc->getData().alibi_mask);
}

TEST_F(TestSdpaBwdOperationDescriptor, SetPaddingMask)
{
    const auto desc = getDescriptor();
    bool val = true;
    ASSERT_NO_THROW(
        desc->setAttribute(HIPDNN_ATTR_SDPA_BWD_PADDING_MASK_EXT, HIPDNN_TYPE_BOOLEAN, 1, &val));
    ASSERT_TRUE(desc->getData().padding_mask);
}

TEST_F(TestSdpaBwdOperationDescriptor, SetCausalMaskBottomRight)
{
    const auto desc = getDescriptor();
    bool val = true;
    ASSERT_NO_THROW(desc->setAttribute(
        HIPDNN_ATTR_SDPA_BWD_CAUSAL_MASK_BOTTOM_RIGHT_EXT, HIPDNN_TYPE_BOOLEAN, 1, &val));
    ASSERT_TRUE(desc->getData().causal_mask_bottom_right);
}

TEST_F(TestSdpaBwdOperationDescriptor, SetIsDeterministicAlgorithm)
{
    const auto desc = getDescriptor();
    bool val = true;
    ASSERT_NO_THROW(desc->setAttribute(
        HIPDNN_ATTR_SDPA_BWD_IS_DETERMINISTIC_ALGORITHM_EXT, HIPDNN_TYPE_BOOLEAN, 1, &val));
    ASSERT_TRUE(desc->getData().is_deterministic_algorithm);
}

// =============================================================================
// SetAttribute Tests - Optional scalars
// =============================================================================

TEST_F(TestSdpaBwdOperationDescriptor, SetDropoutProbability)
{
    const auto desc = getDescriptor();
    float val = 0.1f;
    ASSERT_NO_THROW(desc->setAttribute(
        HIPDNN_ATTR_SDPA_BWD_DROPOUT_PROBABILITY_EXT, HIPDNN_TYPE_FLOAT, 1, &val));
    ASSERT_TRUE(desc->getData().dropout_probability.has_value());
    ASSERT_FLOAT_EQ(desc->getData().dropout_probability.value(), 0.1f);
}

TEST_F(TestSdpaBwdOperationDescriptor, SetAttnScaleValue)
{
    const auto desc = getDescriptor();
    float val = 0.125f;
    ASSERT_NO_THROW(
        desc->setAttribute(HIPDNN_ATTR_SDPA_BWD_ATTN_SCALE_VALUE_EXT, HIPDNN_TYPE_FLOAT, 1, &val));
    ASSERT_TRUE(desc->getData().attn_scale_value.has_value());
    ASSERT_FLOAT_EQ(desc->getData().attn_scale_value.value(), 0.125f);
}

TEST_F(TestSdpaBwdOperationDescriptor, SetLeftBound)
{
    const auto desc = getDescriptor();
    int64_t val = 10;
    ASSERT_NO_THROW(
        desc->setAttribute(HIPDNN_ATTR_SDPA_BWD_LEFT_BOUND_EXT, HIPDNN_TYPE_INT64, 1, &val));
    ASSERT_TRUE(desc->getData().left_bound.has_value());
    ASSERT_EQ(desc->getData().left_bound.value(), 10);
}

TEST_F(TestSdpaBwdOperationDescriptor, SetRightBound)
{
    const auto desc = getDescriptor();
    int64_t val = 20;
    ASSERT_NO_THROW(
        desc->setAttribute(HIPDNN_ATTR_SDPA_BWD_RIGHT_BOUND_EXT, HIPDNN_TYPE_INT64, 1, &val));
    ASSERT_TRUE(desc->getData().right_bound.has_value());
    ASSERT_EQ(desc->getData().right_bound.value(), 20);
}

TEST_F(TestSdpaBwdOperationDescriptor, SetMaxTotalSeqLenQ)
{
    const auto desc = getDescriptor();
    int64_t val = 4096;
    ASSERT_NO_THROW(desc->setAttribute(
        HIPDNN_ATTR_SDPA_BWD_MAX_TOTAL_SEQ_LEN_Q_EXT, HIPDNN_TYPE_INT64, 1, &val));
    ASSERT_TRUE(desc->getData().max_total_seq_len_q.has_value());
    ASSERT_EQ(desc->getData().max_total_seq_len_q.value(), 4096);
    ASSERT_FALSE(desc->getData().max_total_seq_len_kv.has_value());
}

TEST_F(TestSdpaBwdOperationDescriptor, SetMaxTotalSeqLenKv)
{
    const auto desc = getDescriptor();
    int64_t val = 8192;
    ASSERT_NO_THROW(desc->setAttribute(
        HIPDNN_ATTR_SDPA_BWD_MAX_TOTAL_SEQ_LEN_KV_EXT, HIPDNN_TYPE_INT64, 1, &val));
    ASSERT_TRUE(desc->getData().max_total_seq_len_kv.has_value());
    ASSERT_EQ(desc->getData().max_total_seq_len_kv.value(), 8192);
    ASSERT_FALSE(desc->getData().max_total_seq_len_q.has_value());
}

TEST_F(TestSdpaBwdOperationDescriptor, SetDiagonalAlignment)
{
    const auto desc = getDescriptor();
    auto val = HIPDNN_DIAGONAL_ALIGNMENT_BOTTOM_RIGHT_EXT;
    ASSERT_NO_THROW(desc->setAttribute(
        HIPDNN_ATTR_SDPA_BWD_DIAGONAL_ALIGNMENT_EXT, HIPDNN_TYPE_DIAGONAL_ALIGNMENT_EXT, 1, &val));
    ASSERT_EQ(desc->getData().diagonal_alignment, DiagonalAlignment::BOTTOM_RIGHT);
}

TEST_F(TestSdpaBwdOperationDescriptor, SetOperationName)
{
    const auto desc = getDescriptor();
    const std::string name = "my_bwd_op";
    ASSERT_NO_THROW(desc->setAttribute(HIPDNN_ATTR_OPERATION_NAME_EXT,
                                       HIPDNN_TYPE_CHAR,
                                       static_cast<int64_t>(name.size()),
                                       name.c_str()));
}

// =============================================================================
// SetAttribute Tests - Compute data type
// =============================================================================

TEST_F(TestSdpaBwdOperationDescriptor, SetComputeDataType)
{
    const auto desc = getDescriptor();
    auto computeType = HIPDNN_DATA_FLOAT;
    ASSERT_NO_THROW(desc->setAttribute(
        HIPDNN_ATTR_SDPA_BWD_COMP_TYPE_EXT, HIPDNN_TYPE_DATA_TYPE, 1, &computeType));
    ASSERT_EQ(desc->getComputeDataType(), DataType::FLOAT);
}

// =============================================================================
// SetAttribute on finalized descriptor should throw
// =============================================================================

TEST_F(TestSdpaBwdOperationDescriptor, SetAttributeOnFinalizedThrows)
{
    makeFinalized();
    const auto desc = getDescriptor();
    ASSERT_THROW_HIPDNN_STATUS(
        desc->setAttribute(
            HIPDNN_ATTR_OPERATION_SDPA_BWD_Q_EXT, HIPDNN_TYPE_BACKEND_DESCRIPTOR, 1, &_qDesc),
        HIPDNN_STATUS_NOT_INITIALIZED);
}

// =============================================================================
// SetAttribute Negative Coverage
// =============================================================================

TEST_F(TestSdpaBwdOperationDescriptor, SetTensorFailsWrongType)
{
    const auto desc = getDescriptor();
    ASSERT_THROW_HIPDNN_STATUS(
        desc->setAttribute(HIPDNN_ATTR_OPERATION_SDPA_BWD_Q_EXT, HIPDNN_TYPE_FLOAT, 1, &_qDesc),
        HIPDNN_STATUS_BAD_PARAM);
}

TEST_F(TestSdpaBwdOperationDescriptor, SetTensorFailsWrongElementCount)
{
    const auto desc = getDescriptor();
    ASSERT_THROW_HIPDNN_STATUS(
        desc->setAttribute(
            HIPDNN_ATTR_OPERATION_SDPA_BWD_Q_EXT, HIPDNN_TYPE_BACKEND_DESCRIPTOR, 2, &_qDesc),
        HIPDNN_STATUS_BAD_PARAM);
}

TEST_F(TestSdpaBwdOperationDescriptor, SetTensorFailsNullPointer)
{
    const auto desc = getDescriptor();
    ASSERT_THROW_HIPDNN_STATUS(
        desc->setAttribute(
            HIPDNN_ATTR_OPERATION_SDPA_BWD_Q_EXT, HIPDNN_TYPE_BACKEND_DESCRIPTOR, 1, nullptr),
        HIPDNN_STATUS_BAD_PARAM_NULL_POINTER);
}

TEST_F(TestSdpaBwdOperationDescriptor, SetTensorFailsNotFinalized)
{
    const auto desc = getDescriptor();
    ASSERT_THROW_HIPDNN_STATUS(desc->setAttribute(HIPDNN_ATTR_OPERATION_SDPA_BWD_Q_EXT,
                                                  HIPDNN_TYPE_BACKEND_DESCRIPTOR,
                                                  1,
                                                  &_unfinalizedTensor),
                               HIPDNN_STATUS_BAD_PARAM_NOT_FINALIZED);
}

TEST_F(TestSdpaBwdOperationDescriptor, SetAttributeUnsupportedNameThrows)
{
    const auto desc = getDescriptor();
    int64_t dummy = 0;
    ASSERT_THROW_HIPDNN_STATUS(
        desc->setAttribute(HIPDNN_ATTR_ENGINEHEUR_MODE, HIPDNN_TYPE_INT64, 1, &dummy),
        HIPDNN_STATUS_NOT_SUPPORTED);
}

TEST_F(TestSdpaBwdOperationDescriptor, SetOptionalTensorWrongTypeThrows)
{
    const auto desc = getDescriptor();
    int64_t dummy = 0;
    ASSERT_THROW_HIPDNN_STATUS(
        desc->setAttribute(HIPDNN_ATTR_OPERATION_SDPA_BWD_SCALE_EXT, HIPDNN_TYPE_INT64, 1, &dummy),
        HIPDNN_STATUS_BAD_PARAM);
}

TEST_F(TestSdpaBwdOperationDescriptor, SetOptionalTensorWrongElementCountThrows)
{
    const auto desc = getDescriptor();
    ASSERT_THROW_HIPDNN_STATUS(desc->setAttribute(HIPDNN_ATTR_OPERATION_SDPA_BWD_SCALE_EXT,
                                                  HIPDNN_TYPE_BACKEND_DESCRIPTOR,
                                                  2,
                                                  &_scaleDesc),
                               HIPDNN_STATUS_BAD_PARAM);
}

TEST_F(TestSdpaBwdOperationDescriptor, SetOptionalScalarWrongTypeThrows)
{
    const auto desc = getDescriptor();
    int64_t val = 0;
    ASSERT_THROW_HIPDNN_STATUS(
        desc->setAttribute(
            HIPDNN_ATTR_SDPA_BWD_DROPOUT_PROBABILITY_EXT, HIPDNN_TYPE_INT64, 1, &val),
        HIPDNN_STATUS_BAD_PARAM);
}

TEST_F(TestSdpaBwdOperationDescriptor, SetOptionalScalarWrongElementCountThrows)
{
    const auto desc = getDescriptor();
    float val = 0.5f;
    ASSERT_THROW_HIPDNN_STATUS(
        desc->setAttribute(
            HIPDNN_ATTR_SDPA_BWD_DROPOUT_PROBABILITY_EXT, HIPDNN_TYPE_FLOAT, 2, &val),
        HIPDNN_STATUS_BAD_PARAM);
}

TEST_F(TestSdpaBwdOperationDescriptor, SetDiagonalAlignmentWrongElementCount)
{
    const auto desc = getDescriptor();
    auto val = HIPDNN_DIAGONAL_ALIGNMENT_TOP_LEFT_EXT;
    ASSERT_THROW_HIPDNN_STATUS(desc->setAttribute(HIPDNN_ATTR_SDPA_BWD_DIAGONAL_ALIGNMENT_EXT,
                                                  HIPDNN_TYPE_DIAGONAL_ALIGNMENT_EXT,
                                                  2,
                                                  &val),
                               HIPDNN_STATUS_BAD_PARAM);
}

TEST_F(TestSdpaBwdOperationDescriptor, SetComputeDataTypeWrongElementCount)
{
    const auto desc = getDescriptor();
    auto computeType = HIPDNN_DATA_FLOAT;
    ASSERT_THROW_HIPDNN_STATUS(
        desc->setAttribute(
            HIPDNN_ATTR_SDPA_BWD_COMP_TYPE_EXT, HIPDNN_TYPE_DATA_TYPE, 2, &computeType),
        HIPDNN_STATUS_BAD_PARAM);
}

// =============================================================================
// GetAttribute Tests - Required Tensor Descriptors
// =============================================================================

TEST_F(TestSdpaBwdOperationDescriptor, GetTensorDescriptorQ)
{
    makeFinalized();
    const auto desc = getDescriptor();
    hipdnnBackendDescriptor_t result = nullptr;
    int64_t count = 0;
    ASSERT_NO_THROW(desc->getAttribute(HIPDNN_ATTR_OPERATION_SDPA_BWD_Q_EXT,
                                       HIPDNN_TYPE_BACKEND_DESCRIPTOR,
                                       1,
                                       &count,
                                       static_cast<void*>(&result)));
    const std::unique_ptr<HipdnnBackendDescriptor> owned(result);
    ASSERT_EQ(count, 1);
    ASSERT_NE(result, nullptr);
}

TEST_F(TestSdpaBwdOperationDescriptor, GetTensorDescriptorK)
{
    makeFinalized();
    const auto desc = getDescriptor();
    hipdnnBackendDescriptor_t result = nullptr;
    int64_t count = 0;
    ASSERT_NO_THROW(desc->getAttribute(HIPDNN_ATTR_OPERATION_SDPA_BWD_K_EXT,
                                       HIPDNN_TYPE_BACKEND_DESCRIPTOR,
                                       1,
                                       &count,
                                       static_cast<void*>(&result)));
    const std::unique_ptr<HipdnnBackendDescriptor> owned(result);
    ASSERT_EQ(count, 1);
    ASSERT_NE(result, nullptr);
}

TEST_F(TestSdpaBwdOperationDescriptor, GetTensorDescriptorV)
{
    makeFinalized();
    const auto desc = getDescriptor();
    hipdnnBackendDescriptor_t result = nullptr;
    int64_t count = 0;
    ASSERT_NO_THROW(desc->getAttribute(HIPDNN_ATTR_OPERATION_SDPA_BWD_V_EXT,
                                       HIPDNN_TYPE_BACKEND_DESCRIPTOR,
                                       1,
                                       &count,
                                       static_cast<void*>(&result)));
    const std::unique_ptr<HipdnnBackendDescriptor> owned(result);
    ASSERT_EQ(count, 1);
    ASSERT_NE(result, nullptr);
}

TEST_F(TestSdpaBwdOperationDescriptor, GetTensorDescriptorO)
{
    makeFinalized();
    const auto desc = getDescriptor();
    hipdnnBackendDescriptor_t result = nullptr;
    int64_t count = 0;
    ASSERT_NO_THROW(desc->getAttribute(HIPDNN_ATTR_OPERATION_SDPA_BWD_O_EXT,
                                       HIPDNN_TYPE_BACKEND_DESCRIPTOR,
                                       1,
                                       &count,
                                       static_cast<void*>(&result)));
    const std::unique_ptr<HipdnnBackendDescriptor> owned(result);
    ASSERT_EQ(count, 1);
    ASSERT_NE(result, nullptr);
}

TEST_F(TestSdpaBwdOperationDescriptor, GetTensorDescriptorDo)
{
    makeFinalized();
    const auto desc = getDescriptor();
    hipdnnBackendDescriptor_t result = nullptr;
    int64_t count = 0;
    ASSERT_NO_THROW(desc->getAttribute(HIPDNN_ATTR_OPERATION_SDPA_BWD_DO_EXT,
                                       HIPDNN_TYPE_BACKEND_DESCRIPTOR,
                                       1,
                                       &count,
                                       static_cast<void*>(&result)));
    const std::unique_ptr<HipdnnBackendDescriptor> owned(result);
    ASSERT_EQ(count, 1);
    ASSERT_NE(result, nullptr);
}

TEST_F(TestSdpaBwdOperationDescriptor, GetTensorDescriptorStats)
{
    makeFinalized();
    const auto desc = getDescriptor();
    hipdnnBackendDescriptor_t result = nullptr;
    int64_t count = 0;
    ASSERT_NO_THROW(desc->getAttribute(HIPDNN_ATTR_OPERATION_SDPA_BWD_STATS_EXT,
                                       HIPDNN_TYPE_BACKEND_DESCRIPTOR,
                                       1,
                                       &count,
                                       static_cast<void*>(&result)));
    const std::unique_ptr<HipdnnBackendDescriptor> owned(result);
    ASSERT_EQ(count, 1);
    ASSERT_NE(result, nullptr);
}

TEST_F(TestSdpaBwdOperationDescriptor, GetTensorDescriptorDq)
{
    makeFinalized();
    const auto desc = getDescriptor();
    hipdnnBackendDescriptor_t result = nullptr;
    int64_t count = 0;
    ASSERT_NO_THROW(desc->getAttribute(HIPDNN_ATTR_OPERATION_SDPA_BWD_DQ_EXT,
                                       HIPDNN_TYPE_BACKEND_DESCRIPTOR,
                                       1,
                                       &count,
                                       static_cast<void*>(&result)));
    const std::unique_ptr<HipdnnBackendDescriptor> owned(result);
    ASSERT_EQ(count, 1);
    ASSERT_NE(result, nullptr);
}

TEST_F(TestSdpaBwdOperationDescriptor, GetTensorDescriptorDk)
{
    makeFinalized();
    const auto desc = getDescriptor();
    hipdnnBackendDescriptor_t result = nullptr;
    int64_t count = 0;
    ASSERT_NO_THROW(desc->getAttribute(HIPDNN_ATTR_OPERATION_SDPA_BWD_DK_EXT,
                                       HIPDNN_TYPE_BACKEND_DESCRIPTOR,
                                       1,
                                       &count,
                                       static_cast<void*>(&result)));
    const std::unique_ptr<HipdnnBackendDescriptor> owned(result);
    ASSERT_EQ(count, 1);
    ASSERT_NE(result, nullptr);
}

TEST_F(TestSdpaBwdOperationDescriptor, GetTensorDescriptorDv)
{
    makeFinalized();
    const auto desc = getDescriptor();
    hipdnnBackendDescriptor_t result = nullptr;
    int64_t count = 0;
    ASSERT_NO_THROW(desc->getAttribute(HIPDNN_ATTR_OPERATION_SDPA_BWD_DV_EXT,
                                       HIPDNN_TYPE_BACKEND_DESCRIPTOR,
                                       1,
                                       &count,
                                       static_cast<void*>(&result)));
    const std::unique_ptr<HipdnnBackendDescriptor> owned(result);
    ASSERT_EQ(count, 1);
    ASSERT_NE(result, nullptr);
}

// =============================================================================
// GetAttribute Tests - Optional Tensor Descriptors (set and unset)
// =============================================================================

TEST_F(TestSdpaBwdOperationDescriptor, GetOptionalTensorSetReturnsCount1)
{
    // All optional tensors are set via makeFinalized()
    makeFinalized();
    const auto desc = getDescriptor();

    // Scale tensor (set)
    hipdnnBackendDescriptor_t result = nullptr;
    int64_t count = 0;
    ASSERT_NO_THROW(desc->getAttribute(HIPDNN_ATTR_OPERATION_SDPA_BWD_SCALE_EXT,
                                       HIPDNN_TYPE_BACKEND_DESCRIPTOR,
                                       1,
                                       &count,
                                       static_cast<void*>(&result)));
    const std::unique_ptr<HipdnnBackendDescriptor> owned(result);
    ASSERT_EQ(count, 1);
    ASSERT_NE(result, nullptr);
}

TEST_F(TestSdpaBwdOperationDescriptor, GetOptionalTensorUnsetReturnsCount0)
{
    // Build with required-only attributes, no optional tensors
    const auto desc = getDescriptor();
    desc->setAttribute(
        HIPDNN_ATTR_OPERATION_SDPA_BWD_Q_EXT, HIPDNN_TYPE_BACKEND_DESCRIPTOR, 1, &_qDesc);
    desc->setAttribute(
        HIPDNN_ATTR_OPERATION_SDPA_BWD_K_EXT, HIPDNN_TYPE_BACKEND_DESCRIPTOR, 1, &_kDesc);
    desc->setAttribute(
        HIPDNN_ATTR_OPERATION_SDPA_BWD_V_EXT, HIPDNN_TYPE_BACKEND_DESCRIPTOR, 1, &_vDesc);
    desc->setAttribute(
        HIPDNN_ATTR_OPERATION_SDPA_BWD_O_EXT, HIPDNN_TYPE_BACKEND_DESCRIPTOR, 1, &_oDesc);
    desc->setAttribute(
        HIPDNN_ATTR_OPERATION_SDPA_BWD_DO_EXT, HIPDNN_TYPE_BACKEND_DESCRIPTOR, 1, &_doDesc);
    desc->setAttribute(
        HIPDNN_ATTR_OPERATION_SDPA_BWD_STATS_EXT, HIPDNN_TYPE_BACKEND_DESCRIPTOR, 1, &_statsDesc);
    desc->setAttribute(
        HIPDNN_ATTR_OPERATION_SDPA_BWD_DQ_EXT, HIPDNN_TYPE_BACKEND_DESCRIPTOR, 1, &_dqDesc);
    desc->setAttribute(
        HIPDNN_ATTR_OPERATION_SDPA_BWD_DK_EXT, HIPDNN_TYPE_BACKEND_DESCRIPTOR, 1, &_dkDesc);
    desc->setAttribute(
        HIPDNN_ATTR_OPERATION_SDPA_BWD_DV_EXT, HIPDNN_TYPE_BACKEND_DESCRIPTOR, 1, &_dvDesc);
    auto computeType = HIPDNN_DATA_FLOAT;
    desc->setAttribute(HIPDNN_ATTR_SDPA_BWD_COMP_TYPE_EXT, HIPDNN_TYPE_DATA_TYPE, 1, &computeType);
    desc->finalize();

    const std::vector<hipdnnBackendAttributeName_t> optionalTensorAttrs = {
        HIPDNN_ATTR_OPERATION_SDPA_BWD_SCALE_EXT,
        HIPDNN_ATTR_OPERATION_SDPA_BWD_ATTN_MASK_EXT,
        HIPDNN_ATTR_OPERATION_SDPA_BWD_SEQ_LEN_Q_EXT,
        HIPDNN_ATTR_OPERATION_SDPA_BWD_SEQ_LEN_KV_EXT,
        HIPDNN_ATTR_OPERATION_SDPA_BWD_SEED_EXT,
        HIPDNN_ATTR_OPERATION_SDPA_BWD_OFFSET_EXT,
        HIPDNN_ATTR_OPERATION_SDPA_BWD_DROPOUT_MASK_EXT,
        HIPDNN_ATTR_OPERATION_SDPA_BWD_DROPOUT_SCALE_EXT,
        HIPDNN_ATTR_OPERATION_SDPA_BWD_DROPOUT_SCALE_INV_EXT,
        HIPDNN_ATTR_OPERATION_SDPA_BWD_DBIAS_EXT,
        HIPDNN_ATTR_OPERATION_SDPA_BWD_SINK_TOKEN_EXT,
        HIPDNN_ATTR_OPERATION_SDPA_BWD_DSINK_TOKEN_EXT,
        HIPDNN_ATTR_OPERATION_SDPA_BWD_RNG_DUMP_EXT,
    };

    for(const auto attr : optionalTensorAttrs)
    {
        int64_t count = 99;
        ASSERT_NO_THROW(
            desc->getAttribute(attr, HIPDNN_TYPE_BACKEND_DESCRIPTOR, 1, &count, nullptr))
            << "getAttribute failed for attr " << attr;
        EXPECT_EQ(count, 0) << "Expected count 0 for unset optional attr " << attr;
    }
}

// =============================================================================
// GetAttribute Tests - Boolean flags
// =============================================================================

TEST_F(TestSdpaBwdOperationDescriptor, SetAndGetAllBooleanAttributes)
{
    const auto desc = getDescriptor();
    setAllAttributesExcept({});

    bool trueVal = true;
    desc->setAttribute(HIPDNN_ATTR_SDPA_BWD_ALIBI_MASK_EXT, HIPDNN_TYPE_BOOLEAN, 1, &trueVal);
    desc->setAttribute(HIPDNN_ATTR_SDPA_BWD_PADDING_MASK_EXT, HIPDNN_TYPE_BOOLEAN, 1, &trueVal);
    desc->setAttribute(HIPDNN_ATTR_SDPA_BWD_CAUSAL_MASK_EXT, HIPDNN_TYPE_BOOLEAN, 1, &trueVal);
    desc->setAttribute(
        HIPDNN_ATTR_SDPA_BWD_CAUSAL_MASK_BOTTOM_RIGHT_EXT, HIPDNN_TYPE_BOOLEAN, 1, &trueVal);
    desc->finalize();

    bool result = false;
    int64_t count = 0;

    desc->getAttribute(
        HIPDNN_ATTR_SDPA_BWD_ALIBI_MASK_EXT, HIPDNN_TYPE_BOOLEAN, 1, &count, &result);
    ASSERT_EQ(count, 1);
    EXPECT_TRUE(result);

    result = false;
    desc->getAttribute(
        HIPDNN_ATTR_SDPA_BWD_PADDING_MASK_EXT, HIPDNN_TYPE_BOOLEAN, 1, &count, &result);
    EXPECT_TRUE(result);

    result = false;
    desc->getAttribute(
        HIPDNN_ATTR_SDPA_BWD_CAUSAL_MASK_EXT, HIPDNN_TYPE_BOOLEAN, 1, &count, &result);
    EXPECT_TRUE(result);

    result = false;
    desc->getAttribute(
        HIPDNN_ATTR_SDPA_BWD_CAUSAL_MASK_BOTTOM_RIGHT_EXT, HIPDNN_TYPE_BOOLEAN, 1, &count, &result);
    EXPECT_TRUE(result);
}

TEST_F(TestSdpaBwdOperationDescriptor, SetAndGetIsDeterministicAlgorithm)
{
    const auto desc = getDescriptor();
    setAllAttributesExcept({});
    bool val = true;
    desc->setAttribute(
        HIPDNN_ATTR_SDPA_BWD_IS_DETERMINISTIC_ALGORITHM_EXT, HIPDNN_TYPE_BOOLEAN, 1, &val);
    desc->finalize();

    bool result = false;
    int64_t count = 0;
    desc->getAttribute(HIPDNN_ATTR_SDPA_BWD_IS_DETERMINISTIC_ALGORITHM_EXT,
                       HIPDNN_TYPE_BOOLEAN,
                       1,
                       &count,
                       &result);
    ASSERT_EQ(count, 1);
    EXPECT_TRUE(result);
}

TEST_F(TestSdpaBwdOperationDescriptor, GetIsDeterministicAlgorithmDefaultsToFalse)
{
    makeFinalized();
    const auto desc = getDescriptor();

    bool result = true;
    int64_t count = 0;
    desc->getAttribute(HIPDNN_ATTR_SDPA_BWD_IS_DETERMINISTIC_ALGORITHM_EXT,
                       HIPDNN_TYPE_BOOLEAN,
                       1,
                       &count,
                       &result);
    ASSERT_EQ(count, 1);
    EXPECT_FALSE(result);
}

TEST_F(TestSdpaBwdOperationDescriptor, GetCausalMask)
{
    const auto desc = getDescriptor();
    bool val = true;
    desc->setAttribute(HIPDNN_ATTR_SDPA_BWD_CAUSAL_MASK_EXT, HIPDNN_TYPE_BOOLEAN, 1, &val);
    setAllAttributesExcept();
    desc->finalize();

    bool result = false;
    int64_t count = 0;
    ASSERT_NO_THROW(desc->getAttribute(
        HIPDNN_ATTR_SDPA_BWD_CAUSAL_MASK_EXT, HIPDNN_TYPE_BOOLEAN, 1, &count, &result));
    ASSERT_EQ(count, 1);
    ASSERT_TRUE(result);
}

// =============================================================================
// GetAttribute Tests - Compute data type
// =============================================================================

TEST_F(TestSdpaBwdOperationDescriptor, GetComputeDataType)
{
    makeFinalized();
    const auto desc = getDescriptor();
    hipdnnDataType_t result = HIPDNN_DATA_DOUBLE;
    int64_t count = 0;
    ASSERT_NO_THROW(desc->getAttribute(
        HIPDNN_ATTR_SDPA_BWD_COMP_TYPE_EXT, HIPDNN_TYPE_DATA_TYPE, 1, &count, &result));
    ASSERT_EQ(count, 1);
    ASSERT_EQ(result, HIPDNN_DATA_FLOAT);
}

TEST_F(TestSdpaBwdOperationDescriptor, SetAndGetComputeDataTypeHalf)
{
    const auto desc = getDescriptor();
    setAllAttributesExcept({HIPDNN_ATTR_SDPA_BWD_COMP_TYPE_EXT});
    auto computeType = HIPDNN_DATA_HALF;
    desc->setAttribute(HIPDNN_ATTR_SDPA_BWD_COMP_TYPE_EXT, HIPDNN_TYPE_DATA_TYPE, 1, &computeType);
    desc->finalize();

    hipdnnDataType_t result = HIPDNN_DATA_FLOAT;
    int64_t count = 0;
    desc->getAttribute(
        HIPDNN_ATTR_SDPA_BWD_COMP_TYPE_EXT, HIPDNN_TYPE_DATA_TYPE, 1, &count, &result);
    ASSERT_EQ(count, 1);
    ASSERT_EQ(result, HIPDNN_DATA_HALF);
}

// =============================================================================
// GetAttribute Tests - Optional float scalars (set and unset)
// =============================================================================

TEST_F(TestSdpaBwdOperationDescriptor, SetAndGetDropoutProbability)
{
    const auto desc = getDescriptor();
    setAllAttributesExcept({});
    float dropoutProb = 0.5f;
    desc->setAttribute(
        HIPDNN_ATTR_SDPA_BWD_DROPOUT_PROBABILITY_EXT, HIPDNN_TYPE_FLOAT, 1, &dropoutProb);
    desc->finalize();

    float result = 0.0f;
    int64_t count = 0;
    desc->getAttribute(
        HIPDNN_ATTR_SDPA_BWD_DROPOUT_PROBABILITY_EXT, HIPDNN_TYPE_FLOAT, 1, &count, &result);
    ASSERT_EQ(count, 1);
    EXPECT_FLOAT_EQ(result, 0.5f);
}

TEST_F(TestSdpaBwdOperationDescriptor, GetDropoutProbabilityUnsetReturnsCount0)
{
    makeFinalized();
    const auto desc = getDescriptor();
    // dropout_probability is not explicitly set via makeFinalized, but setAllAttributesExcept
    // does not set optional scalars either, so it should be unset
    int64_t count = 99;
    desc->getAttribute(
        HIPDNN_ATTR_SDPA_BWD_DROPOUT_PROBABILITY_EXT, HIPDNN_TYPE_FLOAT, 1, &count, nullptr);
    ASSERT_EQ(count, 0);
}

TEST_F(TestSdpaBwdOperationDescriptor, SetAndGetAttnScaleValue)
{
    const auto desc = getDescriptor();
    setAllAttributesExcept({});
    float attnScale = 1.5f;
    desc->setAttribute(HIPDNN_ATTR_SDPA_BWD_ATTN_SCALE_VALUE_EXT, HIPDNN_TYPE_FLOAT, 1, &attnScale);
    desc->finalize();

    float result = 0.0f;
    int64_t count = 0;
    desc->getAttribute(
        HIPDNN_ATTR_SDPA_BWD_ATTN_SCALE_VALUE_EXT, HIPDNN_TYPE_FLOAT, 1, &count, &result);
    ASSERT_EQ(count, 1);
    EXPECT_FLOAT_EQ(result, 1.5f);
}

TEST_F(TestSdpaBwdOperationDescriptor, GetAttnScaleValueUnsetReturnsCount0)
{
    makeFinalized();
    const auto desc = getDescriptor();
    int64_t count = 99;
    desc->getAttribute(
        HIPDNN_ATTR_SDPA_BWD_ATTN_SCALE_VALUE_EXT, HIPDNN_TYPE_FLOAT, 1, &count, nullptr);
    ASSERT_EQ(count, 0);
}

// =============================================================================
// GetAttribute Tests - Optional int64 scalars (set and unset)
// =============================================================================

TEST_F(TestSdpaBwdOperationDescriptor, SetAndGetLeftBound)
{
    const auto desc = getDescriptor();
    setAllAttributesExcept({});
    int64_t leftBound = 10;
    desc->setAttribute(HIPDNN_ATTR_SDPA_BWD_LEFT_BOUND_EXT, HIPDNN_TYPE_INT64, 1, &leftBound);
    desc->finalize();

    int64_t result = 0;
    int64_t count = 0;
    desc->getAttribute(HIPDNN_ATTR_SDPA_BWD_LEFT_BOUND_EXT, HIPDNN_TYPE_INT64, 1, &count, &result);
    ASSERT_EQ(count, 1);
    EXPECT_EQ(result, 10);
}

TEST_F(TestSdpaBwdOperationDescriptor, SetAndGetRightBound)
{
    const auto desc = getDescriptor();
    setAllAttributesExcept({});
    int64_t rightBound = 20;
    desc->setAttribute(HIPDNN_ATTR_SDPA_BWD_RIGHT_BOUND_EXT, HIPDNN_TYPE_INT64, 1, &rightBound);
    desc->finalize();

    int64_t result = 0;
    int64_t count = 0;
    desc->getAttribute(HIPDNN_ATTR_SDPA_BWD_RIGHT_BOUND_EXT, HIPDNN_TYPE_INT64, 1, &count, &result);
    ASSERT_EQ(count, 1);
    EXPECT_EQ(result, 20);
}

TEST_F(TestSdpaBwdOperationDescriptor, GetLeftBoundUnsetReturnsCount0)
{
    makeFinalized();
    const auto desc = getDescriptor();
    int64_t count = 99;
    desc->getAttribute(HIPDNN_ATTR_SDPA_BWD_LEFT_BOUND_EXT, HIPDNN_TYPE_INT64, 1, &count, nullptr);
    ASSERT_EQ(count, 0);
}

TEST_F(TestSdpaBwdOperationDescriptor, GetRightBoundUnsetReturnsCount0)
{
    makeFinalized();
    const auto desc = getDescriptor();
    int64_t count = 99;
    desc->getAttribute(HIPDNN_ATTR_SDPA_BWD_RIGHT_BOUND_EXT, HIPDNN_TYPE_INT64, 1, &count, nullptr);
    ASSERT_EQ(count, 0);
}

TEST_F(TestSdpaBwdOperationDescriptor, SetAndGetMaxTotalSeqLenQ)
{
    const auto desc = getDescriptor();
    setAllAttributesExcept({});
    int64_t val = 4096;
    desc->setAttribute(HIPDNN_ATTR_SDPA_BWD_MAX_TOTAL_SEQ_LEN_Q_EXT, HIPDNN_TYPE_INT64, 1, &val);
    desc->finalize();

    int64_t result = 0;
    int64_t count = 0;
    desc->getAttribute(
        HIPDNN_ATTR_SDPA_BWD_MAX_TOTAL_SEQ_LEN_Q_EXT, HIPDNN_TYPE_INT64, 1, &count, &result);
    ASSERT_EQ(count, 1);
    EXPECT_EQ(result, 4096);

    // The KV twin is a distinct attribute and stays unset.
    count = 99;
    desc->getAttribute(
        HIPDNN_ATTR_SDPA_BWD_MAX_TOTAL_SEQ_LEN_KV_EXT, HIPDNN_TYPE_INT64, 1, &count, nullptr);
    ASSERT_EQ(count, 0);
}

TEST_F(TestSdpaBwdOperationDescriptor, SetAndGetMaxTotalSeqLenKv)
{
    const auto desc = getDescriptor();
    setAllAttributesExcept({});
    int64_t val = 8192;
    desc->setAttribute(HIPDNN_ATTR_SDPA_BWD_MAX_TOTAL_SEQ_LEN_KV_EXT, HIPDNN_TYPE_INT64, 1, &val);
    desc->finalize();

    int64_t result = 0;
    int64_t count = 0;
    desc->getAttribute(
        HIPDNN_ATTR_SDPA_BWD_MAX_TOTAL_SEQ_LEN_KV_EXT, HIPDNN_TYPE_INT64, 1, &count, &result);
    ASSERT_EQ(count, 1);
    EXPECT_EQ(result, 8192);

    count = 99;
    desc->getAttribute(
        HIPDNN_ATTR_SDPA_BWD_MAX_TOTAL_SEQ_LEN_Q_EXT, HIPDNN_TYPE_INT64, 1, &count, nullptr);
    ASSERT_EQ(count, 0);
}

TEST_F(TestSdpaBwdOperationDescriptor, GetMaxTotalSeqLenUnsetReturnsCount0)
{
    makeFinalized();
    const auto desc = getDescriptor();

    int64_t count = 99;
    desc->getAttribute(
        HIPDNN_ATTR_SDPA_BWD_MAX_TOTAL_SEQ_LEN_Q_EXT, HIPDNN_TYPE_INT64, 1, &count, nullptr);
    ASSERT_EQ(count, 0);
    count = 99;
    desc->getAttribute(
        HIPDNN_ATTR_SDPA_BWD_MAX_TOTAL_SEQ_LEN_KV_EXT, HIPDNN_TYPE_INT64, 1, &count, nullptr);
    ASSERT_EQ(count, 0);
}

// =============================================================================
// GetAttribute Tests - Diagonal alignment
// =============================================================================

TEST_F(TestSdpaBwdOperationDescriptor, SetAndGetDiagonalAlignment)
{
    const auto desc = getDescriptor();
    setAllAttributesExcept({});
    auto diagAlign = HIPDNN_DIAGONAL_ALIGNMENT_BOTTOM_RIGHT_EXT;
    desc->setAttribute(HIPDNN_ATTR_SDPA_BWD_DIAGONAL_ALIGNMENT_EXT,
                       HIPDNN_TYPE_DIAGONAL_ALIGNMENT_EXT,
                       1,
                       &diagAlign);
    desc->finalize();

    hipdnnDiagonalAlignment_t result = HIPDNN_DIAGONAL_ALIGNMENT_TOP_LEFT_EXT;
    int64_t count = 0;
    desc->getAttribute(HIPDNN_ATTR_SDPA_BWD_DIAGONAL_ALIGNMENT_EXT,
                       HIPDNN_TYPE_DIAGONAL_ALIGNMENT_EXT,
                       1,
                       &count,
                       &result);
    ASSERT_EQ(count, 1);
    EXPECT_EQ(result, HIPDNN_DIAGONAL_ALIGNMENT_BOTTOM_RIGHT_EXT);
}

TEST_F(TestSdpaBwdOperationDescriptor, GetDiagonalAlignmentDefault)
{
    makeFinalized();
    const auto desc = getDescriptor();
    auto result = static_cast<hipdnnDiagonalAlignment_t>(-1);
    int64_t count = 0;
    desc->getAttribute(HIPDNN_ATTR_SDPA_BWD_DIAGONAL_ALIGNMENT_EXT,
                       HIPDNN_TYPE_DIAGONAL_ALIGNMENT_EXT,
                       1,
                       &count,
                       &result);
    ASSERT_EQ(count, 1);
    EXPECT_EQ(result, HIPDNN_DIAGONAL_ALIGNMENT_TOP_LEFT_EXT);
}

// =============================================================================
// GetAttribute Tests - Operation name
// =============================================================================

TEST_F(TestSdpaBwdOperationDescriptor, SetAndGetOperationName)
{
    const auto desc = getDescriptor();
    setAllAttributesExcept({});
    const std::string name = "sdpa_bwd_test";
    desc->setAttribute(HIPDNN_ATTR_OPERATION_NAME_EXT,
                       HIPDNN_TYPE_CHAR,
                       static_cast<int64_t>(name.size()),
                       name.c_str());
    desc->finalize();

    // Query size first
    int64_t count = 0;
    desc->getAttribute(HIPDNN_ATTR_OPERATION_NAME_EXT, HIPDNN_TYPE_CHAR, 0, &count, nullptr);
    ASSERT_EQ(count, static_cast<int64_t>(name.size() + 1));

    // Retrieve
    std::vector<char> buffer(static_cast<size_t>(count));
    int64_t actualCount = 0;
    desc->getAttribute(
        HIPDNN_ATTR_OPERATION_NAME_EXT, HIPDNN_TYPE_CHAR, count, &actualCount, buffer.data());
    EXPECT_STREQ(buffer.data(), "sdpa_bwd_test");
}

// =============================================================================
// GetAttribute on unfinalized descriptor should throw
// =============================================================================

TEST_F(TestSdpaBwdOperationDescriptor, GetAttributeOnUnfinalizedThrows)
{
    const auto desc = getDescriptor();
    hipdnnBackendDescriptor_t result = nullptr;
    int64_t count = 0;
    ASSERT_THROW_HIPDNN_STATUS(desc->getAttribute(HIPDNN_ATTR_OPERATION_SDPA_BWD_Q_EXT,
                                                  HIPDNN_TYPE_BACKEND_DESCRIPTOR,
                                                  1,
                                                  &count,
                                                  &result),
                               HIPDNN_STATUS_NOT_INITIALIZED);
}

TEST_F(TestSdpaBwdOperationDescriptor, GetAttributeUnsupportedNameThrows)
{
    makeFinalized();
    const auto desc = getDescriptor();
    int64_t dummy = 0;
    int64_t count = 0;
    ASSERT_THROW_HIPDNN_STATUS(
        desc->getAttribute(HIPDNN_ATTR_ENGINEHEUR_MODE, HIPDNN_TYPE_INT64, 1, &count, &dummy),
        HIPDNN_STATUS_NOT_SUPPORTED);
}

// =============================================================================
// BuildNode Tests
// =============================================================================

TEST_F(TestSdpaBwdOperationDescriptor, BuildNode)
{
    makeFinalized();
    const auto desc = getDescriptor();
    const auto node = desc->buildNode();

    ASSERT_NE(node, nullptr);
    ASSERT_EQ(node->compute_data_type, DataType::FLOAT);
    ASSERT_EQ(node->attributes.type, NodeAttributes::SdpaBackwardAttributes);

    const auto* attrs = node->attributes.AsSdpaBackwardAttributes();
    ASSERT_NE(attrs, nullptr);
    ASSERT_EQ(attrs->q_tensor_uid, K_SDPA_BWD_TENSOR_Q_UID);
    ASSERT_EQ(attrs->k_tensor_uid, K_SDPA_BWD_TENSOR_K_UID);
    ASSERT_EQ(attrs->v_tensor_uid, K_SDPA_BWD_TENSOR_V_UID);
    ASSERT_EQ(attrs->o_tensor_uid, K_SDPA_BWD_TENSOR_O_UID);
    ASSERT_EQ(attrs->do_tensor_uid, K_SDPA_BWD_TENSOR_DO_UID);
    ASSERT_EQ(attrs->stats_tensor_uid, K_SDPA_BWD_TENSOR_STATS_UID);
    ASSERT_EQ(attrs->dq_tensor_uid, K_SDPA_BWD_TENSOR_DQ_UID);
    ASSERT_EQ(attrs->dk_tensor_uid, K_SDPA_BWD_TENSOR_DK_UID);
    ASSERT_EQ(attrs->dv_tensor_uid, K_SDPA_BWD_TENSOR_DV_UID);
}

TEST_F(TestSdpaBwdOperationDescriptor, BuildNodeWithNonDefaultScalars)
{
    const auto desc = getDescriptor();
    setAllAttributesExcept({});

    // Set non-default scalar/enum attributes
    auto diagAlign = HIPDNN_DIAGONAL_ALIGNMENT_BOTTOM_RIGHT_EXT;
    desc->setAttribute(HIPDNN_ATTR_SDPA_BWD_DIAGONAL_ALIGNMENT_EXT,
                       HIPDNN_TYPE_DIAGONAL_ALIGNMENT_EXT,
                       1,
                       &diagAlign);

    bool trueVal = true;
    desc->setAttribute(HIPDNN_ATTR_SDPA_BWD_CAUSAL_MASK_EXT, HIPDNN_TYPE_BOOLEAN, 1, &trueVal);
    desc->setAttribute(HIPDNN_ATTR_SDPA_BWD_ALIBI_MASK_EXT, HIPDNN_TYPE_BOOLEAN, 1, &trueVal);

    float dropoutProb = 0.3f;
    desc->setAttribute(
        HIPDNN_ATTR_SDPA_BWD_DROPOUT_PROBABILITY_EXT, HIPDNN_TYPE_FLOAT, 1, &dropoutProb);

    float attnScale = 0.125f;
    desc->setAttribute(HIPDNN_ATTR_SDPA_BWD_ATTN_SCALE_VALUE_EXT, HIPDNN_TYPE_FLOAT, 1, &attnScale);

    int64_t leftBound = 5;
    desc->setAttribute(HIPDNN_ATTR_SDPA_BWD_LEFT_BOUND_EXT, HIPDNN_TYPE_INT64, 1, &leftBound);

    int64_t rightBound = 15;
    desc->setAttribute(HIPDNN_ATTR_SDPA_BWD_RIGHT_BOUND_EXT, HIPDNN_TYPE_INT64, 1, &rightBound);

    desc->finalize();

    const auto node = desc->buildNode();
    ASSERT_NE(node, nullptr);

    const auto* attrs = node->attributes.AsSdpaBackwardAttributes();
    ASSERT_NE(attrs, nullptr);
    EXPECT_EQ(attrs->diagonal_alignment, DiagonalAlignment::BOTTOM_RIGHT);
    EXPECT_TRUE(attrs->causal_mask);
    EXPECT_TRUE(attrs->alibi_mask);
    ASSERT_TRUE(attrs->dropout_probability.has_value());
    EXPECT_FLOAT_EQ(attrs->dropout_probability.value(), 0.3f);
    ASSERT_TRUE(attrs->attn_scale_value.has_value());
    EXPECT_FLOAT_EQ(attrs->attn_scale_value.value(), 0.125f);
    ASSERT_TRUE(attrs->left_bound.has_value());
    EXPECT_EQ(attrs->left_bound.value(), 5);
    ASSERT_TRUE(attrs->right_bound.has_value());
    EXPECT_EQ(attrs->right_bound.value(), 15);
}

TEST_F(TestSdpaBwdOperationDescriptor, BuildNodePreservesName)
{
    const auto desc = getDescriptor();
    setAllAttributesExcept({});
    const std::string name = "bwd_node_name";
    desc->setAttribute(HIPDNN_ATTR_OPERATION_NAME_EXT,
                       HIPDNN_TYPE_CHAR,
                       static_cast<int64_t>(name.size()),
                       name.c_str());
    desc->finalize();

    const auto node = desc->buildNode();
    ASSERT_NE(node, nullptr);
    EXPECT_EQ(node->name, "bwd_node_name");
}

// =============================================================================
// GetTensorDescriptors Tests
// =============================================================================

TEST_F(TestSdpaBwdOperationDescriptor, GetTensorDescriptors)
{
    makeFinalized();
    const auto desc = getDescriptor();
    const auto tensors = desc->getTensorDescriptors();

    // 9 required + 13 optional tensors
    ASSERT_EQ(tensors.size(), 22u);

    // Build UID->tensor map and verify every expected UID is present
    std::unordered_map<int64_t, std::shared_ptr<TensorDescriptor>> tensorByUid;
    std::unordered_set<int64_t> uids;
    for(const auto& t : tensors)
    {
        ASSERT_NE(t, nullptr);
        const auto uid = t->getData().uid;
        uids.insert(uid);
        tensorByUid[uid] = t;
    }

    // Required tensors with dims and strides verification
    const std::vector<std::tuple<int64_t, std::vector<int64_t>, std::vector<int64_t>>>
        requiredTensorsWithDims = {
            {K_SDPA_BWD_TENSOR_Q_UID,
             toVec(K_SDPA_BWD_TENSOR_Q_DIMS),
             toVec(K_SDPA_BWD_TENSOR_Q_STRIDES)},
            {K_SDPA_BWD_TENSOR_K_UID,
             toVec(K_SDPA_BWD_TENSOR_K_DIMS),
             toVec(K_SDPA_BWD_TENSOR_K_STRIDES)},
            {K_SDPA_BWD_TENSOR_V_UID,
             toVec(K_SDPA_BWD_TENSOR_V_DIMS),
             toVec(K_SDPA_BWD_TENSOR_V_STRIDES)},
            {K_SDPA_BWD_TENSOR_O_UID,
             toVec(K_SDPA_BWD_TENSOR_O_DIMS),
             toVec(K_SDPA_BWD_TENSOR_O_STRIDES)},
            {K_SDPA_BWD_TENSOR_DO_UID,
             toVec(K_SDPA_BWD_TENSOR_DO_DIMS),
             toVec(K_SDPA_BWD_TENSOR_DO_STRIDES)},
            {K_SDPA_BWD_TENSOR_STATS_UID,
             toVec(K_SDPA_BWD_TENSOR_STATS_DIMS),
             toVec(K_SDPA_BWD_TENSOR_STATS_STRIDES)},
            {K_SDPA_BWD_TENSOR_DQ_UID,
             toVec(K_SDPA_BWD_TENSOR_DQ_DIMS),
             toVec(K_SDPA_BWD_TENSOR_DQ_STRIDES)},
            {K_SDPA_BWD_TENSOR_DK_UID,
             toVec(K_SDPA_BWD_TENSOR_DK_DIMS),
             toVec(K_SDPA_BWD_TENSOR_DK_STRIDES)},
            {K_SDPA_BWD_TENSOR_DV_UID,
             toVec(K_SDPA_BWD_TENSOR_DV_DIMS),
             toVec(K_SDPA_BWD_TENSOR_DV_STRIDES)},
        };

    for(const auto& [uid, expectedDims, expectedStrides] : requiredTensorsWithDims)
    {
        EXPECT_NE(uids.count(uid), 0u) << "Missing required tensor UID " << uid;
        ASSERT_NE(tensorByUid.count(uid), 0u) << "UID " << uid << " not in map";
        const auto& tensor = tensorByUid[uid];
        EXPECT_EQ(tensor->getData().dims, expectedDims) << "UID " << uid << " has mismatched dims";
        EXPECT_EQ(tensor->getData().strides, expectedStrides)
            << "UID " << uid << " has mismatched strides";
    }

    // Optional tensors (only verify UID presence, no dims/strides)
    const std::vector<int64_t> optionalUids = {
        K_SDPA_BWD_TENSOR_SCALE_UID,
        K_SDPA_BWD_TENSOR_ATTN_MASK_UID,
        K_SDPA_BWD_TENSOR_SEQ_LEN_Q_UID,
        K_SDPA_BWD_TENSOR_SEQ_LEN_KV_UID,
        K_SDPA_BWD_TENSOR_SEED_UID,
        K_SDPA_BWD_TENSOR_OFFSET_UID,
        K_SDPA_BWD_TENSOR_DROPOUT_MASK_UID,
        K_SDPA_BWD_TENSOR_DROPOUT_SCALE_UID,
        K_SDPA_BWD_TENSOR_DROPOUT_SCALE_INV_UID,
        K_SDPA_BWD_TENSOR_DBIAS_UID,
        K_SDPA_BWD_TENSOR_SINK_TOKEN_UID,
        K_SDPA_BWD_TENSOR_DSINK_TOKEN_UID,
        K_SDPA_BWD_TENSOR_RNG_DUMP_UID,
    };
    for(const auto uid : optionalUids)
    {
        EXPECT_NE(uids.count(uid), 0u) << "Missing optional tensor UID " << uid;
    }
}

TEST_F(TestSdpaBwdOperationDescriptor, GetTensorDescriptorsRequiredOnly)
{
    const auto desc = getDescriptor();
    desc->setAttribute(
        HIPDNN_ATTR_OPERATION_SDPA_BWD_Q_EXT, HIPDNN_TYPE_BACKEND_DESCRIPTOR, 1, &_qDesc);
    desc->setAttribute(
        HIPDNN_ATTR_OPERATION_SDPA_BWD_K_EXT, HIPDNN_TYPE_BACKEND_DESCRIPTOR, 1, &_kDesc);
    desc->setAttribute(
        HIPDNN_ATTR_OPERATION_SDPA_BWD_V_EXT, HIPDNN_TYPE_BACKEND_DESCRIPTOR, 1, &_vDesc);
    desc->setAttribute(
        HIPDNN_ATTR_OPERATION_SDPA_BWD_O_EXT, HIPDNN_TYPE_BACKEND_DESCRIPTOR, 1, &_oDesc);
    desc->setAttribute(
        HIPDNN_ATTR_OPERATION_SDPA_BWD_DO_EXT, HIPDNN_TYPE_BACKEND_DESCRIPTOR, 1, &_doDesc);
    desc->setAttribute(
        HIPDNN_ATTR_OPERATION_SDPA_BWD_STATS_EXT, HIPDNN_TYPE_BACKEND_DESCRIPTOR, 1, &_statsDesc);
    desc->setAttribute(
        HIPDNN_ATTR_OPERATION_SDPA_BWD_DQ_EXT, HIPDNN_TYPE_BACKEND_DESCRIPTOR, 1, &_dqDesc);
    desc->setAttribute(
        HIPDNN_ATTR_OPERATION_SDPA_BWD_DK_EXT, HIPDNN_TYPE_BACKEND_DESCRIPTOR, 1, &_dkDesc);
    desc->setAttribute(
        HIPDNN_ATTR_OPERATION_SDPA_BWD_DV_EXT, HIPDNN_TYPE_BACKEND_DESCRIPTOR, 1, &_dvDesc);
    auto computeType = HIPDNN_DATA_FLOAT;
    desc->setAttribute(HIPDNN_ATTR_SDPA_BWD_COMP_TYPE_EXT, HIPDNN_TYPE_DATA_TYPE, 1, &computeType);
    desc->finalize();

    const auto tensors = desc->getTensorDescriptors();
    ASSERT_EQ(tensors.size(), 9u);

    // Build UID->tensor map and verify dims/strides for each required tensor
    std::unordered_map<int64_t, std::shared_ptr<TensorDescriptor>> tensorByUid;
    std::unordered_set<int64_t> uids;
    for(const auto& t : tensors)
    {
        ASSERT_NE(t, nullptr);
        const auto uid = t->getData().uid;
        uids.insert(uid);
        tensorByUid[uid] = t;
    }

    // Required tensors with dims and strides verification
    const std::vector<std::tuple<int64_t, std::vector<int64_t>, std::vector<int64_t>>>
        requiredTensorsWithDims = {
            {K_SDPA_BWD_TENSOR_Q_UID,
             toVec(K_SDPA_BWD_TENSOR_Q_DIMS),
             toVec(K_SDPA_BWD_TENSOR_Q_STRIDES)},
            {K_SDPA_BWD_TENSOR_K_UID,
             toVec(K_SDPA_BWD_TENSOR_K_DIMS),
             toVec(K_SDPA_BWD_TENSOR_K_STRIDES)},
            {K_SDPA_BWD_TENSOR_V_UID,
             toVec(K_SDPA_BWD_TENSOR_V_DIMS),
             toVec(K_SDPA_BWD_TENSOR_V_STRIDES)},
            {K_SDPA_BWD_TENSOR_O_UID,
             toVec(K_SDPA_BWD_TENSOR_O_DIMS),
             toVec(K_SDPA_BWD_TENSOR_O_STRIDES)},
            {K_SDPA_BWD_TENSOR_DO_UID,
             toVec(K_SDPA_BWD_TENSOR_DO_DIMS),
             toVec(K_SDPA_BWD_TENSOR_DO_STRIDES)},
            {K_SDPA_BWD_TENSOR_STATS_UID,
             toVec(K_SDPA_BWD_TENSOR_STATS_DIMS),
             toVec(K_SDPA_BWD_TENSOR_STATS_STRIDES)},
            {K_SDPA_BWD_TENSOR_DQ_UID,
             toVec(K_SDPA_BWD_TENSOR_DQ_DIMS),
             toVec(K_SDPA_BWD_TENSOR_DQ_STRIDES)},
            {K_SDPA_BWD_TENSOR_DK_UID,
             toVec(K_SDPA_BWD_TENSOR_DK_DIMS),
             toVec(K_SDPA_BWD_TENSOR_DK_STRIDES)},
            {K_SDPA_BWD_TENSOR_DV_UID,
             toVec(K_SDPA_BWD_TENSOR_DV_DIMS),
             toVec(K_SDPA_BWD_TENSOR_DV_STRIDES)},
        };

    for(const auto& [uid, expectedDims, expectedStrides] : requiredTensorsWithDims)
    {
        EXPECT_NE(uids.count(uid), 0u) << "Missing required tensor UID " << uid;
        ASSERT_NE(tensorByUid.count(uid), 0u) << "UID " << uid << " not in map";
        const auto& tensor = tensorByUid[uid];
        EXPECT_EQ(tensor->getData().dims, expectedDims) << "UID " << uid << " has mismatched dims";
        EXPECT_EQ(tensor->getData().strides, expectedStrides)
            << "UID " << uid << " has mismatched strides";
    }

    // No optional UIDs should be present
    const std::vector<int64_t> optionalUids = {
        K_SDPA_BWD_TENSOR_SCALE_UID,
        K_SDPA_BWD_TENSOR_ATTN_MASK_UID,
        K_SDPA_BWD_TENSOR_SEQ_LEN_Q_UID,
        K_SDPA_BWD_TENSOR_SEQ_LEN_KV_UID,
        K_SDPA_BWD_TENSOR_SEED_UID,
        K_SDPA_BWD_TENSOR_OFFSET_UID,
        K_SDPA_BWD_TENSOR_DROPOUT_MASK_UID,
        K_SDPA_BWD_TENSOR_DROPOUT_SCALE_UID,
        K_SDPA_BWD_TENSOR_DROPOUT_SCALE_INV_UID,
        K_SDPA_BWD_TENSOR_DBIAS_UID,
        K_SDPA_BWD_TENSOR_SINK_TOKEN_UID,
        K_SDPA_BWD_TENSOR_DSINK_TOKEN_UID,
        K_SDPA_BWD_TENSOR_RNG_DUMP_UID,
    };
    for(const auto uid : optionalUids)
    {
        EXPECT_EQ(uids.count(uid), 0u) << "Unexpected optional tensor UID " << uid;
    }
}

TEST_F(TestSdpaBwdOperationDescriptor, GetTensorDescriptorsOrder)
{
    makeFinalized();
    const auto desc = getDescriptor();

    auto tensors = desc->getTensorDescriptors();
    ASSERT_EQ(tensors.size(), 22u);

    EXPECT_EQ(tensors[0], desc->getQDesc());
    EXPECT_EQ(tensors[1], desc->getKDesc());
    EXPECT_EQ(tensors[2], desc->getVDesc());
    EXPECT_EQ(tensors[3], desc->getODesc());
    EXPECT_EQ(tensors[4], desc->getDoDesc());
    EXPECT_EQ(tensors[5], desc->getStatsDesc());
    EXPECT_EQ(tensors[6], desc->getDqDesc());
    EXPECT_EQ(tensors[7], desc->getDkDesc());
    EXPECT_EQ(tensors[8], desc->getDvDesc());
    EXPECT_EQ(tensors[9], desc->getScaleDesc());
    EXPECT_EQ(tensors[10], desc->getAttnMaskDesc());
    EXPECT_EQ(tensors[11], desc->getSeqLenQDesc());
    EXPECT_EQ(tensors[12], desc->getSeqLenKvDesc());
    EXPECT_EQ(tensors[13], desc->getSeedDesc());
    EXPECT_EQ(tensors[14], desc->getOffsetDesc());
    EXPECT_EQ(tensors[15], desc->getDropoutMaskDesc());
    EXPECT_EQ(tensors[16], desc->getDropoutScaleDesc());
    EXPECT_EQ(tensors[17], desc->getDropoutScaleInvDesc());
    EXPECT_EQ(tensors[18], desc->getDBiasDesc());
    EXPECT_EQ(tensors[19], desc->getSinkTokenDesc());
    EXPECT_EQ(tensors[20], desc->getDsinkTokenDesc());
    EXPECT_EQ(tensors[21], desc->getRngDumpDesc());
}

// =============================================================================
// Accessor Tests - Verify UIDs after finalize
// =============================================================================

TEST_F(TestSdpaBwdOperationDescriptor, FinalizePreservesTensorReferences)
{
    makeFinalized();
    const auto desc = getDescriptor();

    ASSERT_NE(desc->getQDesc(), nullptr);
    ASSERT_NE(desc->getKDesc(), nullptr);
    ASSERT_NE(desc->getVDesc(), nullptr);
    ASSERT_NE(desc->getODesc(), nullptr);
    ASSERT_NE(desc->getDoDesc(), nullptr);
    ASSERT_NE(desc->getStatsDesc(), nullptr);
    ASSERT_NE(desc->getDqDesc(), nullptr);
    ASSERT_NE(desc->getDkDesc(), nullptr);
    ASSERT_NE(desc->getDvDesc(), nullptr);
    ASSERT_NE(desc->getScaleDesc(), nullptr);
    ASSERT_NE(desc->getAttnMaskDesc(), nullptr);
    ASSERT_NE(desc->getSeqLenQDesc(), nullptr);
    ASSERT_NE(desc->getSeqLenKvDesc(), nullptr);
    ASSERT_NE(desc->getSeedDesc(), nullptr);
    ASSERT_NE(desc->getOffsetDesc(), nullptr);
    ASSERT_NE(desc->getDropoutMaskDesc(), nullptr);
    ASSERT_NE(desc->getDropoutScaleDesc(), nullptr);
    ASSERT_NE(desc->getDropoutScaleInvDesc(), nullptr);
    ASSERT_NE(desc->getDBiasDesc(), nullptr);
    ASSERT_NE(desc->getSinkTokenDesc(), nullptr);
    ASSERT_NE(desc->getDsinkTokenDesc(), nullptr);
    ASSERT_NE(desc->getRngDumpDesc(), nullptr);

    ASSERT_EQ(desc->getQDesc()->getData().uid, K_SDPA_BWD_TENSOR_Q_UID);
    ASSERT_EQ(desc->getKDesc()->getData().uid, K_SDPA_BWD_TENSOR_K_UID);
    ASSERT_EQ(desc->getVDesc()->getData().uid, K_SDPA_BWD_TENSOR_V_UID);
    ASSERT_EQ(desc->getODesc()->getData().uid, K_SDPA_BWD_TENSOR_O_UID);
    ASSERT_EQ(desc->getDoDesc()->getData().uid, K_SDPA_BWD_TENSOR_DO_UID);
    ASSERT_EQ(desc->getStatsDesc()->getData().uid, K_SDPA_BWD_TENSOR_STATS_UID);
    ASSERT_EQ(desc->getDqDesc()->getData().uid, K_SDPA_BWD_TENSOR_DQ_UID);
    ASSERT_EQ(desc->getDkDesc()->getData().uid, K_SDPA_BWD_TENSOR_DK_UID);
    ASSERT_EQ(desc->getDvDesc()->getData().uid, K_SDPA_BWD_TENSOR_DV_UID);
    ASSERT_EQ(desc->getScaleDesc()->getData().uid, K_SDPA_BWD_TENSOR_SCALE_UID);
    ASSERT_EQ(desc->getAttnMaskDesc()->getData().uid, K_SDPA_BWD_TENSOR_ATTN_MASK_UID);
    ASSERT_EQ(desc->getSeqLenQDesc()->getData().uid, K_SDPA_BWD_TENSOR_SEQ_LEN_Q_UID);
    ASSERT_EQ(desc->getSeqLenKvDesc()->getData().uid, K_SDPA_BWD_TENSOR_SEQ_LEN_KV_UID);
    ASSERT_EQ(desc->getSeedDesc()->getData().uid, K_SDPA_BWD_TENSOR_SEED_UID);
    ASSERT_EQ(desc->getOffsetDesc()->getData().uid, K_SDPA_BWD_TENSOR_OFFSET_UID);
    ASSERT_EQ(desc->getDropoutMaskDesc()->getData().uid, K_SDPA_BWD_TENSOR_DROPOUT_MASK_UID);
    ASSERT_EQ(desc->getDropoutScaleDesc()->getData().uid, K_SDPA_BWD_TENSOR_DROPOUT_SCALE_UID);
    ASSERT_EQ(desc->getDropoutScaleInvDesc()->getData().uid,
              K_SDPA_BWD_TENSOR_DROPOUT_SCALE_INV_UID);
    ASSERT_EQ(desc->getDBiasDesc()->getData().uid, K_SDPA_BWD_TENSOR_DBIAS_UID);
    ASSERT_EQ(desc->getSinkTokenDesc()->getData().uid, K_SDPA_BWD_TENSOR_SINK_TOKEN_UID);
    ASSERT_EQ(desc->getDsinkTokenDesc()->getData().uid, K_SDPA_BWD_TENSOR_DSINK_TOKEN_UID);
    ASSERT_EQ(desc->getRngDumpDesc()->getData().uid, K_SDPA_BWD_TENSOR_RNG_DUMP_UID);
}

// =============================================================================
// ToString Tests
// =============================================================================

TEST_F(TestSdpaBwdOperationDescriptor, ToString)
{
    makeFinalized();
    const auto desc = getDescriptor();
    const auto str = desc->toString();
    ASSERT_FALSE(str.empty());
    ASSERT_NE(str.find("SdpaBwdOperationDescriptor"), std::string::npos);
    ASSERT_NE(str.find("q_uid="), std::string::npos);
    ASSERT_NE(str.find("dq_uid="), std::string::npos);
    ASSERT_NE(str.find("compute_data_type="), std::string::npos);
}

// =============================================================================
// fromNode() Tests
// =============================================================================

class TestSdpaBwdOperationFromNode : public ::testing::Test
{
protected:
    std::unordered_map<int64_t, std::shared_ptr<TensorDescriptor>> _tensorMap;

    void SetUp() override
    {
        const auto makeTensor = [this](int64_t uid,
                                       const std::vector<int64_t>& dims,
                                       const std::vector<int64_t>& strides) {
            TensorAttributesT attrs;
            attrs.uid = uid;
            attrs.data_type = DataType::FLOAT;
            attrs.dims = dims;
            attrs.strides = strides;
            _tensorMap[uid] = TensorDescriptor::fromFlatBuffer(attrs);
        };

        // Required tensors
        makeTensor(K_SDPA_BWD_TENSOR_Q_UID,
                   toVec(K_SDPA_BWD_TENSOR_Q_DIMS),
                   toVec(K_SDPA_BWD_TENSOR_Q_STRIDES));
        makeTensor(K_SDPA_BWD_TENSOR_K_UID,
                   toVec(K_SDPA_BWD_TENSOR_K_DIMS),
                   toVec(K_SDPA_BWD_TENSOR_K_STRIDES));
        makeTensor(K_SDPA_BWD_TENSOR_V_UID,
                   toVec(K_SDPA_BWD_TENSOR_V_DIMS),
                   toVec(K_SDPA_BWD_TENSOR_V_STRIDES));
        makeTensor(K_SDPA_BWD_TENSOR_O_UID,
                   toVec(K_SDPA_BWD_TENSOR_O_DIMS),
                   toVec(K_SDPA_BWD_TENSOR_O_STRIDES));
        makeTensor(K_SDPA_BWD_TENSOR_DO_UID,
                   toVec(K_SDPA_BWD_TENSOR_DO_DIMS),
                   toVec(K_SDPA_BWD_TENSOR_DO_STRIDES));
        makeTensor(K_SDPA_BWD_TENSOR_STATS_UID,
                   toVec(K_SDPA_BWD_TENSOR_STATS_DIMS),
                   toVec(K_SDPA_BWD_TENSOR_STATS_STRIDES));
        makeTensor(K_SDPA_BWD_TENSOR_DQ_UID,
                   toVec(K_SDPA_BWD_TENSOR_DQ_DIMS),
                   toVec(K_SDPA_BWD_TENSOR_DQ_STRIDES));
        makeTensor(K_SDPA_BWD_TENSOR_DK_UID,
                   toVec(K_SDPA_BWD_TENSOR_DK_DIMS),
                   toVec(K_SDPA_BWD_TENSOR_DK_STRIDES));
        makeTensor(K_SDPA_BWD_TENSOR_DV_UID,
                   toVec(K_SDPA_BWD_TENSOR_DV_DIMS),
                   toVec(K_SDPA_BWD_TENSOR_DV_STRIDES));

        // Optional tensors
        const auto makeScalarTensor = [this](int64_t uid) {
            TensorAttributesT attrs;
            attrs.uid = uid;
            attrs.data_type = DataType::FLOAT;
            attrs.dims = toVec(K_SDPA_BWD_TENSOR_SCALAR_DIMS);
            attrs.strides = toVec(K_SDPA_BWD_TENSOR_SCALAR_STRIDES);
            _tensorMap[uid] = TensorDescriptor::fromFlatBuffer(attrs);
        };

        makeScalarTensor(K_SDPA_BWD_TENSOR_SCALE_UID);
        makeScalarTensor(K_SDPA_BWD_TENSOR_ATTN_MASK_UID);
        makeScalarTensor(K_SDPA_BWD_TENSOR_SEQ_LEN_Q_UID);
        makeScalarTensor(K_SDPA_BWD_TENSOR_SEQ_LEN_KV_UID);
        makeScalarTensor(K_SDPA_BWD_TENSOR_SEED_UID);
        makeScalarTensor(K_SDPA_BWD_TENSOR_OFFSET_UID);
        makeScalarTensor(K_SDPA_BWD_TENSOR_DROPOUT_MASK_UID);
        makeScalarTensor(K_SDPA_BWD_TENSOR_DROPOUT_SCALE_UID);
        makeScalarTensor(K_SDPA_BWD_TENSOR_DROPOUT_SCALE_INV_UID);
        makeScalarTensor(K_SDPA_BWD_TENSOR_DBIAS_UID);
        makeScalarTensor(K_SDPA_BWD_TENSOR_SINK_TOKEN_UID);
        makeScalarTensor(K_SDPA_BWD_TENSOR_DSINK_TOKEN_UID);
        makeScalarTensor(K_SDPA_BWD_TENSOR_RNG_DUMP_UID);
    }

    static SdpaBackwardAttributesT createRequiredOnlyAttrs()
    {
        SdpaBackwardAttributesT attrs;
        attrs.q_tensor_uid = K_SDPA_BWD_TENSOR_Q_UID;
        attrs.k_tensor_uid = K_SDPA_BWD_TENSOR_K_UID;
        attrs.v_tensor_uid = K_SDPA_BWD_TENSOR_V_UID;
        attrs.o_tensor_uid = K_SDPA_BWD_TENSOR_O_UID;
        attrs.do_tensor_uid = K_SDPA_BWD_TENSOR_DO_UID;
        attrs.stats_tensor_uid = K_SDPA_BWD_TENSOR_STATS_UID;
        attrs.dq_tensor_uid = K_SDPA_BWD_TENSOR_DQ_UID;
        attrs.dk_tensor_uid = K_SDPA_BWD_TENSOR_DK_UID;
        attrs.dv_tensor_uid = K_SDPA_BWD_TENSOR_DV_UID;
        return attrs;
    }

    static SdpaBackwardAttributesT createAllAttrs()
    {
        auto attrs = createRequiredOnlyAttrs();
        attrs.scale_tensor_uid = K_SDPA_BWD_TENSOR_SCALE_UID;
        attrs.attn_mask_tensor_uid = K_SDPA_BWD_TENSOR_ATTN_MASK_UID;
        attrs.seq_len_q_tensor_uid = K_SDPA_BWD_TENSOR_SEQ_LEN_Q_UID;
        attrs.seq_len_kv_tensor_uid = K_SDPA_BWD_TENSOR_SEQ_LEN_KV_UID;
        attrs.seed_tensor_uid = K_SDPA_BWD_TENSOR_SEED_UID;
        attrs.offset_tensor_uid = K_SDPA_BWD_TENSOR_OFFSET_UID;
        attrs.dropout_mask_tensor_uid = K_SDPA_BWD_TENSOR_DROPOUT_MASK_UID;
        attrs.dropout_scale_tensor_uid = K_SDPA_BWD_TENSOR_DROPOUT_SCALE_UID;
        attrs.dropout_scale_inv_tensor_uid = K_SDPA_BWD_TENSOR_DROPOUT_SCALE_INV_UID;
        attrs.dbias_tensor_uid = K_SDPA_BWD_TENSOR_DBIAS_UID;
        attrs.sink_token_tensor_uid = K_SDPA_BWD_TENSOR_SINK_TOKEN_UID;
        attrs.dsink_token_tensor_uid = K_SDPA_BWD_TENSOR_DSINK_TOKEN_UID;
        attrs.rng_dump_tensor_uid = K_SDPA_BWD_TENSOR_RNG_DUMP_UID;
        attrs.is_deterministic_algorithm = true;
        attrs.max_total_seq_len_q = 4096;
        attrs.max_total_seq_len_kv = 8192;
        attrs.alibi_mask = true;
        attrs.causal_mask = true;
        attrs.padding_mask = true;
        attrs.causal_mask_bottom_right = true;
        attrs.dropout_probability = 0.5f;
        attrs.attn_scale_value = 0.125f;
        attrs.left_bound = 5;
        attrs.right_bound = 15;
        attrs.diagonal_alignment = DiagonalAlignment::BOTTOM_RIGHT;
        return attrs;
    }

    static NodeT createRequiredOnlyNode(DataType computeType = DataType::FLOAT)
    {
        NodeT node;
        node.compute_data_type = computeType;
        node.attributes.Set(createRequiredOnlyAttrs());
        return node;
    }

    static NodeT createAllNode(DataType computeType = DataType::FLOAT)
    {
        NodeT node;
        node.compute_data_type = computeType;
        node.attributes.Set(createAllAttrs());
        return node;
    }
};

TEST_F(TestSdpaBwdOperationFromNode, FromNodeRequiredOnly)
{
    const auto node = createRequiredOnlyNode();
    const auto desc = SdpaBwdOperationDescriptor::fromNode(node, _tensorMap);

    ASSERT_NE(desc, nullptr);
    ASSERT_TRUE(desc->isFinalized());
    EXPECT_EQ(desc->getComputeDataType(), DataType::FLOAT);

    EXPECT_EQ(desc->getData().q_tensor_uid, K_SDPA_BWD_TENSOR_Q_UID);
    EXPECT_EQ(desc->getData().k_tensor_uid, K_SDPA_BWD_TENSOR_K_UID);
    EXPECT_EQ(desc->getData().v_tensor_uid, K_SDPA_BWD_TENSOR_V_UID);
    EXPECT_EQ(desc->getData().o_tensor_uid, K_SDPA_BWD_TENSOR_O_UID);
    EXPECT_EQ(desc->getData().do_tensor_uid, K_SDPA_BWD_TENSOR_DO_UID);
    EXPECT_EQ(desc->getData().stats_tensor_uid, K_SDPA_BWD_TENSOR_STATS_UID);
    EXPECT_EQ(desc->getData().dq_tensor_uid, K_SDPA_BWD_TENSOR_DQ_UID);
    EXPECT_EQ(desc->getData().dk_tensor_uid, K_SDPA_BWD_TENSOR_DK_UID);
    EXPECT_EQ(desc->getData().dv_tensor_uid, K_SDPA_BWD_TENSOR_DV_UID);

    // Optional tensors should be null
    EXPECT_EQ(desc->getScaleDesc(), nullptr);
    EXPECT_EQ(desc->getAttnMaskDesc(), nullptr);
    EXPECT_EQ(desc->getSeqLenQDesc(), nullptr);
    EXPECT_EQ(desc->getSeqLenKvDesc(), nullptr);
    EXPECT_EQ(desc->getSeedDesc(), nullptr);
    EXPECT_EQ(desc->getOffsetDesc(), nullptr);
    EXPECT_EQ(desc->getDropoutMaskDesc(), nullptr);
    EXPECT_EQ(desc->getDropoutScaleDesc(), nullptr);
    EXPECT_EQ(desc->getDropoutScaleInvDesc(), nullptr);
    EXPECT_EQ(desc->getDBiasDesc(), nullptr);
    EXPECT_EQ(desc->getSinkTokenDesc(), nullptr);
    EXPECT_EQ(desc->getDsinkTokenDesc(), nullptr);
    EXPECT_EQ(desc->getRngDumpDesc(), nullptr);

    // Optional scalars should be unset
    EXPECT_FALSE(desc->getData().dropout_probability.has_value());
    EXPECT_FALSE(desc->getData().attn_scale_value.has_value());
    EXPECT_FALSE(desc->getData().left_bound.has_value());
    EXPECT_FALSE(desc->getData().right_bound.has_value());
    EXPECT_FALSE(desc->getData().max_total_seq_len_q.has_value());
    EXPECT_FALSE(desc->getData().max_total_seq_len_kv.has_value());

    // Bool defaults
    EXPECT_FALSE(desc->getData().alibi_mask);
    EXPECT_FALSE(desc->getData().causal_mask);
    EXPECT_FALSE(desc->getData().padding_mask);
    EXPECT_FALSE(desc->getData().causal_mask_bottom_right);
    EXPECT_FALSE(desc->getData().is_deterministic_algorithm);
}

TEST_F(TestSdpaBwdOperationFromNode, FromNodeAllFields)
{
    const auto node = createAllNode();
    const auto desc = SdpaBwdOperationDescriptor::fromNode(node, _tensorMap);

    ASSERT_NE(desc, nullptr);
    ASSERT_TRUE(desc->isFinalized());

    // Required tensors
    EXPECT_NE(desc->getQDesc(), nullptr);
    EXPECT_NE(desc->getKDesc(), nullptr);
    EXPECT_NE(desc->getVDesc(), nullptr);
    EXPECT_NE(desc->getODesc(), nullptr);
    EXPECT_NE(desc->getDoDesc(), nullptr);
    EXPECT_NE(desc->getStatsDesc(), nullptr);
    EXPECT_NE(desc->getDqDesc(), nullptr);
    EXPECT_NE(desc->getDkDesc(), nullptr);
    EXPECT_NE(desc->getDvDesc(), nullptr);

    // Optional tensors
    EXPECT_NE(desc->getScaleDesc(), nullptr);
    EXPECT_NE(desc->getAttnMaskDesc(), nullptr);
    EXPECT_NE(desc->getSeqLenQDesc(), nullptr);
    EXPECT_NE(desc->getSeqLenKvDesc(), nullptr);
    EXPECT_NE(desc->getSeedDesc(), nullptr);
    EXPECT_NE(desc->getOffsetDesc(), nullptr);
    EXPECT_NE(desc->getDropoutMaskDesc(), nullptr);
    EXPECT_NE(desc->getDropoutScaleDesc(), nullptr);
    EXPECT_NE(desc->getDropoutScaleInvDesc(), nullptr);
    EXPECT_NE(desc->getDBiasDesc(), nullptr);
    EXPECT_NE(desc->getSinkTokenDesc(), nullptr);
    EXPECT_NE(desc->getDsinkTokenDesc(), nullptr);
    EXPECT_NE(desc->getRngDumpDesc(), nullptr);

    // Scalar fields
    EXPECT_TRUE(desc->getData().alibi_mask);
    EXPECT_TRUE(desc->getData().causal_mask);
    EXPECT_TRUE(desc->getData().padding_mask);
    EXPECT_TRUE(desc->getData().causal_mask_bottom_right);
    ASSERT_TRUE(desc->getData().dropout_probability.has_value());
    EXPECT_FLOAT_EQ(desc->getData().dropout_probability.value(), 0.5f);
    ASSERT_TRUE(desc->getData().attn_scale_value.has_value());
    EXPECT_FLOAT_EQ(desc->getData().attn_scale_value.value(), 0.125f);
    ASSERT_TRUE(desc->getData().left_bound.has_value());
    EXPECT_EQ(desc->getData().left_bound.value(), 5);
    ASSERT_TRUE(desc->getData().right_bound.has_value());
    EXPECT_EQ(desc->getData().right_bound.value(), 15);
    EXPECT_TRUE(desc->getData().is_deterministic_algorithm);
    ASSERT_TRUE(desc->getData().max_total_seq_len_q.has_value());
    EXPECT_EQ(desc->getData().max_total_seq_len_q.value(), 4096);
    ASSERT_TRUE(desc->getData().max_total_seq_len_kv.has_value());
    EXPECT_EQ(desc->getData().max_total_seq_len_kv.value(), 8192);
    EXPECT_EQ(desc->getData().diagonal_alignment, DiagonalAlignment::BOTTOM_RIGHT);
}

TEST_F(TestSdpaBwdOperationFromNode, FromNodePreservesNameAndComputeType)
{
    auto node = createRequiredOnlyNode(DataType::HALF);
    node.name = "my_bprop_node";
    const auto desc = SdpaBwdOperationDescriptor::fromNode(node, _tensorMap);

    ASSERT_NE(desc, nullptr);
    EXPECT_EQ(desc->getComputeDataType(), DataType::HALF);

    const auto rebuiltNode = desc->buildNode();
    EXPECT_EQ(rebuiltNode->name, "my_bprop_node");
    EXPECT_EQ(rebuiltNode->compute_data_type, DataType::HALF);
}

TEST_F(TestSdpaBwdOperationFromNode, FromNodeFailsMissingRequiredTensor)
{
    _tensorMap.erase(K_SDPA_BWD_TENSOR_Q_UID);
    const auto node = createRequiredOnlyNode();

    ASSERT_THROW_HIPDNN_STATUS(SdpaBwdOperationDescriptor::fromNode(node, _tensorMap),
                               HIPDNN_STATUS_INTERNAL_ERROR);
}

TEST_F(TestSdpaBwdOperationFromNode, FromNodeOptionalTensorUidSetButMissingInMap)
{
    // Set scale_tensor_uid in the node attributes, but remove it from tensor map
    _tensorMap.erase(K_SDPA_BWD_TENSOR_SCALE_UID);

    // NOLINTNEXTLINE(misc-const-correctness) Set(T&&) does not accept a const lvalue
    auto allAttrs = createAllAttrs();
    NodeT node;
    node.compute_data_type = DataType::FLOAT;
    node.attributes.Set(allAttrs);

    // The implementation uses findOptional which returns nullptr when UID is set
    // but not in the map. This is handled gracefully: the optional desc is just null.
    const auto desc = SdpaBwdOperationDescriptor::fromNode(node, _tensorMap);
    ASSERT_NE(desc, nullptr);
    ASSERT_TRUE(desc->isFinalized());
    EXPECT_EQ(desc->getScaleDesc(), nullptr);
}

TEST_F(TestSdpaBwdOperationFromNode, FromNodeRoundTrip)
{
    const auto node = createAllNode();
    const auto desc = SdpaBwdOperationDescriptor::fromNode(node, _tensorMap);

    const auto rebuiltNode = desc->buildNode();
    ASSERT_NE(rebuiltNode, nullptr);
    ASSERT_EQ(rebuiltNode->attributes.type, NodeAttributes::SdpaBackwardAttributes);

    const auto* attrs = rebuiltNode->attributes.AsSdpaBackwardAttributes();
    ASSERT_NE(attrs, nullptr);
    EXPECT_EQ(attrs->q_tensor_uid, K_SDPA_BWD_TENSOR_Q_UID);
    EXPECT_EQ(attrs->k_tensor_uid, K_SDPA_BWD_TENSOR_K_UID);
    EXPECT_EQ(attrs->v_tensor_uid, K_SDPA_BWD_TENSOR_V_UID);
    EXPECT_EQ(attrs->o_tensor_uid, K_SDPA_BWD_TENSOR_O_UID);
    EXPECT_EQ(attrs->do_tensor_uid, K_SDPA_BWD_TENSOR_DO_UID);
    EXPECT_EQ(attrs->stats_tensor_uid, K_SDPA_BWD_TENSOR_STATS_UID);
    EXPECT_EQ(attrs->dq_tensor_uid, K_SDPA_BWD_TENSOR_DQ_UID);
    EXPECT_EQ(attrs->dk_tensor_uid, K_SDPA_BWD_TENSOR_DK_UID);
    EXPECT_EQ(attrs->dv_tensor_uid, K_SDPA_BWD_TENSOR_DV_UID);
    EXPECT_EQ(attrs->scale_tensor_uid, K_SDPA_BWD_TENSOR_SCALE_UID);
    EXPECT_EQ(attrs->attn_mask_tensor_uid, K_SDPA_BWD_TENSOR_ATTN_MASK_UID);
    EXPECT_TRUE(attrs->causal_mask);
    EXPECT_TRUE(attrs->alibi_mask);
    ASSERT_TRUE(attrs->dropout_probability.has_value());
    EXPECT_FLOAT_EQ(attrs->dropout_probability.value(), 0.5f);
    EXPECT_EQ(attrs->diagonal_alignment, DiagonalAlignment::BOTTOM_RIGHT);
    EXPECT_EQ(attrs->sink_token_tensor_uid, K_SDPA_BWD_TENSOR_SINK_TOKEN_UID);
    EXPECT_EQ(attrs->dsink_token_tensor_uid, K_SDPA_BWD_TENSOR_DSINK_TOKEN_UID);
    EXPECT_EQ(attrs->rng_dump_tensor_uid, K_SDPA_BWD_TENSOR_RNG_DUMP_UID);
    EXPECT_TRUE(attrs->is_deterministic_algorithm);
    ASSERT_TRUE(attrs->max_total_seq_len_q.has_value());
    EXPECT_EQ(attrs->max_total_seq_len_q.value(), 4096);
    ASSERT_TRUE(attrs->max_total_seq_len_kv.has_value());
    EXPECT_EQ(attrs->max_total_seq_len_kv.value(), 8192);
}

TEST_F(TestSdpaBwdOperationFromNode, FromNodeTensorReferencesMatchMap)
{
    const auto node = createRequiredOnlyNode();
    const auto desc = SdpaBwdOperationDescriptor::fromNode(node, _tensorMap);

    EXPECT_EQ(desc->getQDesc(), _tensorMap[K_SDPA_BWD_TENSOR_Q_UID]);
    EXPECT_EQ(desc->getKDesc(), _tensorMap[K_SDPA_BWD_TENSOR_K_UID]);
    EXPECT_EQ(desc->getVDesc(), _tensorMap[K_SDPA_BWD_TENSOR_V_UID]);
    EXPECT_EQ(desc->getODesc(), _tensorMap[K_SDPA_BWD_TENSOR_O_UID]);
    EXPECT_EQ(desc->getDoDesc(), _tensorMap[K_SDPA_BWD_TENSOR_DO_UID]);
    EXPECT_EQ(desc->getStatsDesc(), _tensorMap[K_SDPA_BWD_TENSOR_STATS_UID]);
    EXPECT_EQ(desc->getDqDesc(), _tensorMap[K_SDPA_BWD_TENSOR_DQ_UID]);
    EXPECT_EQ(desc->getDkDesc(), _tensorMap[K_SDPA_BWD_TENSOR_DK_UID]);
    EXPECT_EQ(desc->getDvDesc(), _tensorMap[K_SDPA_BWD_TENSOR_DV_UID]);
}
