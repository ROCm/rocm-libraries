// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <hipdnn_frontend/Types.hpp>
#include <hipdnn_frontend/attributes/SdpaAttributes.hpp>
#include <hipdnn_frontend/detail/DescriptorUnpackHelpers.hpp>
#include <memory>
#include <optional>
#include <unordered_map>

namespace hipdnn_frontend::detail
{

[[nodiscard]] inline Error unpackSdpaFwdOperation(
    hipdnnBackendDescriptor_t opDesc,
    std::unordered_map<int64_t, std::shared_ptr<graph::TensorAttributes>>& tensorMap,
    graph::SdpaAttributes& attributes)
{
    std::shared_ptr<graph::TensorAttributes> qTensor;
    HIPDNN_CHECK_ERROR(unpackAndRegisterTensor(
        opDesc, HIPDNN_ATTR_OPERATION_SDPA_FWD_QDESC, tensorMap, qTensor, "sdpa Q_EXT tensor"));
    attributes.set_q(qTensor);

    std::shared_ptr<graph::TensorAttributes> kTensor;
    HIPDNN_CHECK_ERROR(unpackAndRegisterTensor(
        opDesc, HIPDNN_ATTR_OPERATION_SDPA_FWD_KDESC, tensorMap, kTensor, "sdpa K_EXT tensor"));
    attributes.set_k(kTensor);

    std::shared_ptr<graph::TensorAttributes> vTensor;
    HIPDNN_CHECK_ERROR(unpackAndRegisterTensor(
        opDesc, HIPDNN_ATTR_OPERATION_SDPA_FWD_VDESC, tensorMap, vTensor, "sdpa V_EXT tensor"));
    attributes.set_v(vTensor);

    std::shared_ptr<graph::TensorAttributes> oTensor;
    HIPDNN_CHECK_ERROR(unpackAndRegisterTensor(
        opDesc, HIPDNN_ATTR_OPERATION_SDPA_FWD_ODESC, tensorMap, oTensor, "sdpa O_EXT tensor"));
    attributes.set_o(oTensor);

    std::shared_ptr<graph::TensorAttributes> biasTensor;
    HIPDNN_CHECK_ERROR(unpackOptionalTensor(opDesc,
                                            HIPDNN_ATTR_OPERATION_SDPA_FWD_ATTN_MASK_EXT,
                                            tensorMap,
                                            biasTensor,
                                            "sdpa ATTN_MASK_EXT tensor"));
    if(biasTensor)
    {
        attributes.set_bias(biasTensor);
    }

    std::shared_ptr<graph::TensorAttributes> attnScaleTensor;
    HIPDNN_CHECK_ERROR(unpackOptionalTensor(opDesc,
                                            HIPDNN_ATTR_OPERATION_SDPA_FWD_SCALEDESC,
                                            tensorMap,
                                            attnScaleTensor,
                                            "sdpa SCALE_EXT tensor"));
    if(attnScaleTensor)
    {
        attributes.set_attn_scale(attnScaleTensor);
    }

    std::shared_ptr<graph::TensorAttributes> seqLenQTensor;
    HIPDNN_CHECK_ERROR(unpackOptionalTensor(opDesc,
                                            HIPDNN_ATTR_OPERATION_SDPA_FWD_SEQ_LEN_QDESC,
                                            tensorMap,
                                            seqLenQTensor,
                                            "sdpa SEQ_LEN_Q_EXT tensor"));
    if(seqLenQTensor)
    {
        attributes.set_seq_len_q(seqLenQTensor);
    }

    std::shared_ptr<graph::TensorAttributes> seqLenKvTensor;
    HIPDNN_CHECK_ERROR(unpackOptionalTensor(opDesc,
                                            HIPDNN_ATTR_OPERATION_SDPA_FWD_SEQ_LEN_KVDESC,
                                            tensorMap,
                                            seqLenKvTensor,
                                            "sdpa SEQ_LEN_KV_EXT tensor"));
    if(seqLenKvTensor)
    {
        attributes.set_seq_len_kv(seqLenKvTensor);
    }

    std::shared_ptr<graph::TensorAttributes> cuSeqLenQTensor;
    HIPDNN_CHECK_ERROR(unpackOptionalTensor(opDesc,
                                            HIPDNN_ATTR_OPERATION_SDPA_FWD_CU_SEQ_LEN_QDESC,
                                            tensorMap,
                                            cuSeqLenQTensor,
                                            "sdpa CU_SEQ_LEN_Q tensor"));
    if(cuSeqLenQTensor)
    {
        attributes.set_cu_seq_len_q(cuSeqLenQTensor);
    }

    std::shared_ptr<graph::TensorAttributes> cuSeqLenKvTensor;
    HIPDNN_CHECK_ERROR(unpackOptionalTensor(opDesc,
                                            HIPDNN_ATTR_OPERATION_SDPA_FWD_CU_SEQ_LEN_KVDESC,
                                            tensorMap,
                                            cuSeqLenKvTensor,
                                            "sdpa CU_SEQ_LEN_KV tensor"));
    if(cuSeqLenKvTensor)
    {
        attributes.set_cu_seq_len_kv(cuSeqLenKvTensor);
    }

    std::shared_ptr<graph::TensorAttributes> seedTensor;
    HIPDNN_CHECK_ERROR(unpackOptionalTensor(opDesc,
                                            HIPDNN_ATTR_OPERATION_SDPA_FWD_SEED_EXT,
                                            tensorMap,
                                            seedTensor,
                                            "sdpa SEED_EXT tensor"));
    if(seedTensor)
    {
        attributes.set_seed(seedTensor);
    }

    std::shared_ptr<graph::TensorAttributes> offsetTensor;
    HIPDNN_CHECK_ERROR(unpackOptionalTensor(opDesc,
                                            HIPDNN_ATTR_OPERATION_SDPA_FWD_OFFSET_EXT,
                                            tensorMap,
                                            offsetTensor,
                                            "sdpa OFFSET_EXT tensor"));
    if(offsetTensor)
    {
        attributes.set_offset(offsetTensor);
    }

    std::shared_ptr<graph::TensorAttributes> dropoutMaskTensor;
    HIPDNN_CHECK_ERROR(unpackOptionalTensor(opDesc,
                                            HIPDNN_ATTR_OPERATION_SDPA_FWD_DROPOUT_MASK_EXT,
                                            tensorMap,
                                            dropoutMaskTensor,
                                            "sdpa DROPOUT_MASK_EXT tensor"));
    if(dropoutMaskTensor)
    {
        attributes.set_dropout_mask(dropoutMaskTensor);
    }

    std::shared_ptr<graph::TensorAttributes> dropoutScaleTensor;
    HIPDNN_CHECK_ERROR(unpackOptionalTensor(opDesc,
                                            HIPDNN_ATTR_OPERATION_SDPA_FWD_DROPOUT_SCALE_EXT,
                                            tensorMap,
                                            dropoutScaleTensor,
                                            "sdpa DROPOUT_SCALE_EXT tensor"));
    if(dropoutScaleTensor)
    {
        attributes.set_dropout_scale(dropoutScaleTensor);
    }

    std::shared_ptr<graph::TensorAttributes> pageTableKTensor;
    HIPDNN_CHECK_ERROR(unpackOptionalTensor(opDesc,
                                            HIPDNN_ATTR_OPERATION_SDPA_FWD_PAGE_TABLE_KDESC,
                                            tensorMap,
                                            pageTableKTensor,
                                            "sdpa PAGE_TABLE_K_EXT tensor"));
    if(pageTableKTensor)
    {
        attributes.set_paged_attention_k_table(pageTableKTensor);
    }

    std::shared_ptr<graph::TensorAttributes> pageTableVTensor;
    HIPDNN_CHECK_ERROR(unpackOptionalTensor(opDesc,
                                            HIPDNN_ATTR_OPERATION_SDPA_FWD_PAGE_TABLE_VDESC,
                                            tensorMap,
                                            pageTableVTensor,
                                            "sdpa PAGE_TABLE_V_EXT tensor"));
    if(pageTableVTensor)
    {
        attributes.set_paged_attention_v_table(pageTableVTensor);
    }

    std::shared_ptr<graph::TensorAttributes> blockMaskTensor;
    HIPDNN_CHECK_ERROR(unpackOptionalTensor(opDesc,
                                            HIPDNN_ATTR_OPERATION_SDPA_FWD_BLOCK_MASK_DESC,
                                            tensorMap,
                                            blockMaskTensor,
                                            "sdpa BLOCK_MASK_EXT tensor"));
    if(blockMaskTensor)
    {
        attributes.set_block_mask(blockMaskTensor);
    }

    std::shared_ptr<graph::TensorAttributes> sinkTokenTensor;
    HIPDNN_CHECK_ERROR(unpackOptionalTensor(opDesc,
                                            HIPDNN_ATTR_OPERATION_SDPA_FWD_SINK_TOKEN_EXT,
                                            tensorMap,
                                            sinkTokenTensor,
                                            "sdpa SINK_TOKEN_EXT tensor"));
    if(sinkTokenTensor)
    {
        attributes.set_sink_token(sinkTokenTensor);
    }

    std::shared_ptr<graph::TensorAttributes> descaleQTensor;
    HIPDNN_CHECK_ERROR(unpackOptionalTensor(opDesc,
                                            HIPDNN_ATTR_OPERATION_SDPA_FWD_DESCALE_Q_EXT,
                                            tensorMap,
                                            descaleQTensor,
                                            "sdpa DESCALE_Q_EXT tensor"));
    if(descaleQTensor)
    {
        attributes.set_descale_q(descaleQTensor);
    }

    std::shared_ptr<graph::TensorAttributes> descaleKTensor;
    HIPDNN_CHECK_ERROR(unpackOptionalTensor(opDesc,
                                            HIPDNN_ATTR_OPERATION_SDPA_FWD_DESCALE_K_EXT,
                                            tensorMap,
                                            descaleKTensor,
                                            "sdpa DESCALE_K_EXT tensor"));
    if(descaleKTensor)
    {
        attributes.set_descale_k(descaleKTensor);
    }

    std::shared_ptr<graph::TensorAttributes> descaleVTensor;
    HIPDNN_CHECK_ERROR(unpackOptionalTensor(opDesc,
                                            HIPDNN_ATTR_OPERATION_SDPA_FWD_DESCALE_V_EXT,
                                            tensorMap,
                                            descaleVTensor,
                                            "sdpa DESCALE_V_EXT tensor"));
    if(descaleVTensor)
    {
        attributes.set_descale_v(descaleVTensor);
    }

    std::shared_ptr<graph::TensorAttributes> descaleSTensor;
    HIPDNN_CHECK_ERROR(unpackOptionalTensor(opDesc,
                                            HIPDNN_ATTR_OPERATION_SDPA_FWD_DESCALE_S_EXT,
                                            tensorMap,
                                            descaleSTensor,
                                            "sdpa DESCALE_S_EXT tensor"));
    if(descaleSTensor)
    {
        attributes.set_descale_s(descaleSTensor);
    }

    std::shared_ptr<graph::TensorAttributes> scaleSTensor;
    HIPDNN_CHECK_ERROR(unpackOptionalTensor(opDesc,
                                            HIPDNN_ATTR_OPERATION_SDPA_FWD_SCALE_S_EXT,
                                            tensorMap,
                                            scaleSTensor,
                                            "sdpa SCALE_S_EXT tensor"));
    if(scaleSTensor)
    {
        attributes.set_scale_s(scaleSTensor);
    }

    std::shared_ptr<graph::TensorAttributes> scaleOTensor;
    HIPDNN_CHECK_ERROR(unpackOptionalTensor(opDesc,
                                            HIPDNN_ATTR_OPERATION_SDPA_FWD_SCALE_O_EXT,
                                            tensorMap,
                                            scaleOTensor,
                                            "sdpa SCALE_O_EXT tensor"));
    if(scaleOTensor)
    {
        attributes.set_scale_o(scaleOTensor);
    }

    std::shared_ptr<graph::TensorAttributes> statsTensor;
    HIPDNN_CHECK_ERROR(unpackOptionalTensor(opDesc,
                                            HIPDNN_ATTR_OPERATION_SDPA_FWD_STATSDESC,
                                            tensorMap,
                                            statsTensor,
                                            "sdpa STATS_EXT tensor"));
    if(statsTensor)
    {
        attributes.set_stats(statsTensor);
    }

    std::shared_ptr<graph::TensorAttributes> maxOutputTensor;
    HIPDNN_CHECK_ERROR(unpackOptionalTensor(opDesc,
                                            HIPDNN_ATTR_OPERATION_SDPA_FWD_MAX_EXT,
                                            tensorMap,
                                            maxOutputTensor,
                                            "sdpa MAX_EXT tensor"));
    if(maxOutputTensor)
    {
        attributes.set_logit_max(maxOutputTensor);
    }

    std::shared_ptr<graph::TensorAttributes> sumExpTensor;
    HIPDNN_CHECK_ERROR(unpackOptionalTensor(opDesc,
                                            HIPDNN_ATTR_OPERATION_SDPA_FWD_SUM_EXP_EXT,
                                            tensorMap,
                                            sumExpTensor,
                                            "sdpa SUM_EXP_EXT tensor"));
    if(sumExpTensor)
    {
        attributes.set_score_sum_exp(sumExpTensor);
    }

    std::shared_ptr<graph::TensorAttributes> rngDumpTensor;
    HIPDNN_CHECK_ERROR(unpackOptionalTensor(opDesc,
                                            HIPDNN_ATTR_OPERATION_SDPA_FWD_RNG_DUMP_EXT,
                                            tensorMap,
                                            rngDumpTensor,
                                            "sdpa RNG_DUMP_EXT tensor"));
    if(rngDumpTensor)
    {
        attributes.set_rng_dump(rngDumpTensor);
    }

    std::shared_ptr<graph::TensorAttributes> amaxSTensor;
    HIPDNN_CHECK_ERROR(unpackOptionalTensor(opDesc,
                                            HIPDNN_ATTR_OPERATION_SDPA_FWD_AMAX_S_EXT,
                                            tensorMap,
                                            amaxSTensor,
                                            "sdpa AMAX_S_EXT tensor"));
    if(amaxSTensor)
    {
        attributes.set_amax_s(amaxSTensor);
    }

    std::shared_ptr<graph::TensorAttributes> amaxOTensor;
    HIPDNN_CHECK_ERROR(unpackOptionalTensor(opDesc,
                                            HIPDNN_ATTR_OPERATION_SDPA_FWD_AMAX_O_EXT,
                                            tensorMap,
                                            amaxOTensor,
                                            "sdpa AMAX_O_EXT tensor"));
    if(amaxOTensor)
    {
        attributes.set_amax_o(amaxOTensor);
    }

    // Unpack mma_core_mode. The backend reports count=0 when the field was never
    // set (the packer skips the setAttribute call for NOT_SET because the C-API
    // has no mapping for the sentinel), and unpackGraphDataType returns
    // DataType::NOT_SET in that case — which is the default we want to keep.
    {
        auto [mmaCoreMode, mmaCoreModeErr] = unpackGraphDataType(
            opDesc, HIPDNN_ATTR_SDPA_FWD_MMA_CORE_MODE_EXT, "sdpa mma_core_mode");
        if(mmaCoreModeErr.is_bad())
        {
            return mmaCoreModeErr;
        }
        attributes.mma_core_mode = mmaCoreMode;
    }

    {
        std::optional<bool> opt;
        HIPDNN_CHECK_ERROR(getDescriptorAttrOptionalScalar(opDesc,
                                                           HIPDNN_ATTR_SDPA_FWD_GENERATE_STATS_EXT,
                                                           HIPDNN_TYPE_BOOLEAN,
                                                           opt,
                                                           "sdpa generate_stats"));
        attributes.generate_stats = opt;
    }

    {
        std::optional<bool> opt;
        HIPDNN_CHECK_ERROR(getDescriptorAttrOptionalScalar(opDesc,
                                                           HIPDNN_ATTR_SDPA_FWD_ALIBI_MASK_EXT,
                                                           HIPDNN_TYPE_BOOLEAN,
                                                           opt,
                                                           "sdpa alibi_mask"));
        attributes.alibi_mask = opt.value_or(false);
    }

    {
        std::optional<bool> opt;
        HIPDNN_CHECK_ERROR(getDescriptorAttrOptionalScalar(opDesc,
                                                           HIPDNN_ATTR_SDPA_FWD_PADDING_MASK_EXT,
                                                           HIPDNN_TYPE_BOOLEAN,
                                                           opt,
                                                           "sdpa padding_mask"));
        attributes.padding_mask = opt.value_or(false);
    }

    {
        std::optional<bool> opt;
        HIPDNN_CHECK_ERROR(getDescriptorAttrOptionalScalar(opDesc,
                                                           HIPDNN_ATTR_SDPA_FWD_CAUSAL_MASK_EXT,
                                                           HIPDNN_TYPE_BOOLEAN,
                                                           opt,
                                                           "sdpa causal_mask"));
        attributes.causal_mask = opt.value_or(false);
    }

    {
        std::optional<bool> opt;
        HIPDNN_CHECK_ERROR(
            getDescriptorAttrOptionalScalar(opDesc,
                                            HIPDNN_ATTR_SDPA_FWD_CAUSAL_MASK_BOTTOM_RIGHT_EXT,
                                            HIPDNN_TYPE_BOOLEAN,
                                            opt,
                                            "sdpa causal_mask_bottom_right"));
        attributes.causal_mask_bottom_right = opt.value_or(false);
    }

    HIPDNN_CHECK_ERROR(getDescriptorAttrOptionalScalar(opDesc,
                                                       HIPDNN_ATTR_SDPA_FWD_DROPOUT_PROBABILITY_EXT,
                                                       HIPDNN_TYPE_FLOAT,
                                                       attributes.dropout_probability,
                                                       "sdpa dropout_probability"));

    HIPDNN_CHECK_ERROR(getDescriptorAttrOptionalScalar(opDesc,
                                                       HIPDNN_ATTR_SDPA_FWD_ATTN_SCALE_VALUE_EXT,
                                                       HIPDNN_TYPE_FLOAT,
                                                       attributes.attn_scale_value,
                                                       "sdpa attn_scale_value"));

    HIPDNN_CHECK_ERROR(getDescriptorAttrOptionalScalar(opDesc,
                                                       HIPDNN_ATTR_SDPA_FWD_LEFT_BOUND_EXT,
                                                       HIPDNN_TYPE_INT64,
                                                       attributes.left_bound,
                                                       "sdpa left_bound"));

    HIPDNN_CHECK_ERROR(getDescriptorAttrOptionalScalar(opDesc,
                                                       HIPDNN_ATTR_SDPA_FWD_RIGHT_BOUND_EXT,
                                                       HIPDNN_TYPE_INT64,
                                                       attributes.right_bound,
                                                       "sdpa right_bound"));

    HIPDNN_CHECK_ERROR(getDescriptorAttrOptionalScalar(opDesc,
                                                       HIPDNN_ATTR_SDPA_FWD_MAX_SEQ_LEN_KV_EXT,
                                                       HIPDNN_TYPE_INT32,
                                                       attributes.max_seq_len_kv,
                                                       "sdpa max_seq_len_kv"));

    hipdnnDiagonalAlignment_t diagonalAlignment{};
    HIPDNN_CHECK_ERROR(getDescriptorAttrScalar(opDesc,
                                               HIPDNN_ATTR_SDPA_FWD_DIAGONAL_ALIGNMENT_EXT,
                                               HIPDNN_TYPE_DIAGONAL_ALIGNMENT_EXT,
                                               diagonalAlignment,
                                               "sdpa diagonal_alignment"));
    auto [diagonalAlignmentResult, diagonalAlignmentErr]
        = fromHipdnnDiagonalAlignment(diagonalAlignment);
    if(diagonalAlignmentErr.is_bad())
    {
        return diagonalAlignmentErr;
    }
    attributes.set_diagonal_alignment(diagonalAlignmentResult);

    hipdnnAttentionImplementation_t implementation{};
    HIPDNN_CHECK_ERROR(getDescriptorAttrScalar(opDesc,
                                               HIPDNN_ATTR_SDPA_FWD_IMPLEMENTATION_EXT,
                                               HIPDNN_TYPE_ATTENTION_IMPLEMENTATION_EXT,
                                               implementation,
                                               "sdpa implementation"));
    auto [implementationResult, implementationErr]
        = fromHipdnnAttentionImplementation(implementation);
    if(implementationErr.is_bad())
    {
        return implementationErr;
    }
    attributes.set_implementation(implementationResult);

    auto [dt, dtErr]
        = unpackGraphDataType(opDesc, HIPDNN_ATTR_SDPA_FWD_COMP_TYPE_EXT, "sdpa compute data type");
    if(dtErr.is_bad())
    {
        return dtErr;
    }
    attributes.set_compute_data_type(dt);

    std::string opName;
    HIPDNN_CHECK_ERROR(
        getDescriptorAttrString(opDesc, HIPDNN_ATTR_OPERATION_NAME_EXT, opName, "operation name"));
    attributes.set_name(opName);

    return {};
}

} // namespace hipdnn_frontend::detail
