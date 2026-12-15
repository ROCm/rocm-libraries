// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include <hipdnn-gpu-ref/GpuFpReferenceSdpa.hpp>
#include <hipdnn-gpu-ref/ShallowGpuTensor.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/sdpa_backward_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferDatatypeMapping.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/PlanUtils.hpp>
#include <hipdnn_test_sdk/utilities/detail/FlatbufferTensorAttributesUtils.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/SdpaRules.hpp>

#include "GpuScalarOperand.hpp"
#include "IGpuGraphNodePlanBuilder.hpp"
#include "IGpuGraphNodePlanExecutor.hpp"

namespace hipdnn_integration_tests::gpu_graph_executor::detail
{

struct GpuSdpaBwdParams
{
    using Attrs = hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT;

    static std::optional<Attrs>
        unpackOptional(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* attributes)
    {
        return attributes != nullptr
                   ? std::make_optional(
                         hipdnn_test_sdk::detail::unpackTensorAttributes(*attributes))
                   : std::nullopt;
    }

    Attrs qTensor;
    Attrs kTensor;
    Attrs vTensor;
    Attrs oTensor;
    Attrs doTensor;
    Attrs statsTensor;
    Attrs dqTensor;
    Attrs dkTensor;
    Attrs dvTensor;
    // Folded scale operand (scale tensor, else baked attn_scale_value); absent means 1.0.
    std::optional<Attrs> scaleTensor;
    std::optional<Attrs> attnMaskTensor;
    std::optional<Attrs> dBiasTensor;
    std::optional<Attrs> seqLenQTensor;
    std::optional<Attrs> seqLenKvTensor;
    // Explicit-mask dropout (cuDNN custom dropout): mask, scale, and optional scale_inv.
    std::optional<Attrs> dropoutMaskTensor;
    std::optional<Attrs> dropoutScaleTensor;
    std::optional<Attrs> dropoutScaleInvTensor;
    // Philox dropout checked through RNG_DUMP: dropoutMaskTensor is the rng_dump tensor, scale is
    // 1 / (1 - p) and scale_inv is (1 - p).
    std::optional<float> philoxDropoutScale;
    std::optional<float> philoxDropoutScaleInv;
    // Philox dropout without RNG_DUMP: the plan draws the mask; philoxDropoutScale and
    // philoxDropoutScaleInv are 1 / (1 - p) and (1 - p).
    std::optional<PhiloxDrawParams> philoxDraw;
    // Attention sink (input) and its gradient (output): FLOAT or the graph I/O dtype each.
    std::optional<Attrs> sinkTensor;
    std::optional<Attrs> dSinkTensor;
    bool alibi = false;
    int64_t leftBound = -1;
    int64_t rightBound = -1;
    bool topLeftAlignment = true;
};

// The Q/K/V/O/dO/dQ/dK/dV and mask data types are read at run time and passed to HipRTC as kernel
// defines; the kernel for a type combination is compiled the first time it is launched.
class GpuSdpaBwdPlan : public IGpuGraphNodePlanExecutor
{
public:
    explicit GpuSdpaBwdPlan(GpuSdpaBwdParams&& params)
        : _params(std::move(params))
    {
    }

    void execute(const std::unordered_map<int64_t, void*>& variantPack) override
    {
        using hipdnn_gpu_ref::ShallowGpuTensor;
        const auto q = operandOf(_params.qTensor, variantPack);
        const auto k = operandOf(_params.kTensor, variantPack);
        const auto v = operandOf(_params.vTensor, variantPack);
        const auto o = operandOf(_params.oTensor, variantPack);
        const auto dO = operandOf(_params.doTensor, variantPack);
        const auto dQ = operandOf(_params.dqTensor, variantPack);
        const auto dK = operandOf(_params.dkTensor, variantPack);
        const auto dV = operandOf(_params.dvTensor, variantPack);
        ShallowGpuTensor<float> stats(variantPack.at(_params.statsTensor.uid),
                                      _params.statsTensor.dims,
                                      _params.statsTensor.strides);

        std::optional<hipdnn_gpu_ref::SdpaOperand> mask;
        std::optional<hipdnn_gpu_ref::SdpaOperand> dBias;
        for(auto [attrs, operand] :
            {std::pair{&_params.attnMaskTensor, &mask}, std::pair{&_params.dBiasTensor, &dBias}})
        {
            if(attrs->has_value())
            {
                *operand = operandOf(**attrs, variantPack);
            }
        }
        std::optional<ShallowGpuTensor<int32_t>> seqLenQ;
        std::optional<ShallowGpuTensor<int32_t>> seqLenKv;
        if(_params.seqLenQTensor.has_value() && _params.seqLenKvTensor.has_value())
        {
            seqLenQ.emplace(variantPack.at(_params.seqLenQTensor->uid),
                            _params.seqLenQTensor->dims,
                            _params.seqLenQTensor->strides);
            seqLenKv.emplace(variantPack.at(_params.seqLenKvTensor->uid),
                             _params.seqLenKvTensor->dims,
                             _params.seqLenKvTensor->strides);
        }

        std::optional<ShallowGpuTensor<float>> dropoutMask;
        std::optional<float> dropoutScale;
        std::optional<float> dropoutScaleInv;
        std::unique_ptr<hipdnn_data_sdk::utilities::Tensor<float>> drawnMask;
        if(_params.philoxDraw.has_value())
        {
            drawnMask = hipdnn_gpu_ref::GpuFpReferenceSdpa::drawPhiloxKeepMask(
                resolveInt64Operand(_params.philoxDraw->seed, variantPack, "SDPA dropout seed"),
                resolveInt64Operand(_params.philoxDraw->offset, variantPack, "SDPA dropout offset"),
                _params.philoxDraw->probability,
                _params.qTensor.dims[0],
                _params.qTensor.dims[1],
                _params.qTensor.dims[2],
                _params.kTensor.dims[2]);
            dropoutMask.emplace(
                drawnMask->memory().deviceData(), drawnMask->dims(), drawnMask->strides());
            dropoutScale = _params.philoxDropoutScale;
            dropoutScaleInv = _params.philoxDropoutScaleInv;
        }
        else if(_params.dropoutMaskTensor.has_value() && _params.philoxDropoutScale.has_value())
        {
            // The engine's dumped keep mask is the reference's explicit mask.
            dropoutMask.emplace(variantPack.at(_params.dropoutMaskTensor->uid),
                                _params.dropoutMaskTensor->dims,
                                _params.dropoutMaskTensor->strides);
            dropoutScale = _params.philoxDropoutScale;
            dropoutScaleInv = _params.philoxDropoutScaleInv;
        }
        else if(_params.dropoutMaskTensor.has_value() && _params.dropoutScaleTensor.has_value())
        {
            dropoutMask.emplace(variantPack.at(_params.dropoutMaskTensor->uid),
                                _params.dropoutMaskTensor->dims,
                                _params.dropoutMaskTensor->strides);
            dropoutScale = resolveScalarOperand(
                *_params.dropoutScaleTensor, variantPack, "SDPA dropout scale");
        }
        if(_params.dropoutScaleInvTensor.has_value())
        {
            dropoutScaleInv = resolveScalarOperand(
                *_params.dropoutScaleInvTensor, variantPack, "SDPA dropout scale inverse");
        }

        // Sink and dSink are each FLOAT or the Q dtype; the kernel reads either, so each one's own
        // data type goes along.
        std::optional<hipdnn_gpu_ref::SdpaOperand> sink;
        std::optional<hipdnn_gpu_ref::SdpaOperand> dSink;
        for(auto [attrs, operand] :
            {std::pair{&_params.sinkTensor, &sink}, std::pair{&_params.dSinkTensor, &dSink}})
        {
            if(attrs->has_value())
            {
                *operand = operandOf(**attrs, variantPack);
            }
        }

        std::optional<float> attnScale;
        if(_params.scaleTensor.has_value())
        {
            attnScale = resolveScalarOperand(*_params.scaleTensor, variantPack, "SDPA scale");
        }

        // The kernel computes in FLOAT whatever the node's compute type says.
        hipdnn_gpu_ref::GpuFpReferenceSdpa::bprop(
            hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
            q,
            k,
            v,
            o,
            dO,
            dQ,
            dK,
            dV,
            mask.has_value() ? &mask.value() : nullptr,
            dBias.has_value() ? &dBias.value() : nullptr,
            sink.has_value() ? &sink.value() : nullptr,
            dSink.has_value() ? &dSink.value() : nullptr,
            hipdnn_gpu_ref::GpuSdpaBwdOptions<float>{}
                .setScale(attnScale)
                .setLse(&stats)
                .setBand(_params.leftBound, _params.rightBound, _params.topLeftAlignment)
                .setSeqLens(seqLenQ.has_value() ? &seqLenQ.value() : nullptr,
                            seqLenKv.has_value() ? &seqLenKv.value() : nullptr)
                .setDropout(dropoutMask.has_value() ? &dropoutMask.value() : nullptr,
                            dropoutScale,
                            dropoutScaleInv)
                .setAlibi(_params.alibi));
    }

private:
    // A tensor as the run-time typed reference takes it: its data type, device buffer and layout.
    static hipdnn_gpu_ref::SdpaOperand
        operandOf(const GpuSdpaBwdParams::Attrs& tensor,
                  const std::unordered_map<int64_t, void*>& variantPack)
    {
        return {tensor.data_type, variantPack.at(tensor.uid), tensor.dims, tensor.strides};
    }

    GpuSdpaBwdParams _params;
};

// Applicability is the shared data-type rule (reference_rules::acceptsSdpaBwd) plus
// isSupportedSdpaBwdNode, which the CPU SdpaBwdPlanBuilder shares.
class GpuSdpaBwdPlanBuilder : public IGpuGraphNodePlanBuilder
{
public:
    bool isApplicable(
        const hipdnn_flatbuffers_sdk::data_objects::Node& node,
        const std::unordered_map<int64_t,
                                 const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
            tensorMap) const override
    {
        const auto* attrs = node.attributes_as_SdpaBackwardAttributes();
        if(attrs == nullptr
           || !hipdnn_test_sdk::utilities::reference_rules::sdpaBwdTensorsPresent(*attrs,
                                                                                  tensorMap))
        {
            return false;
        }

        const auto types
            = hipdnn_test_sdk::utilities::reference_rules::sdpaBwdDataTypes(node, tensorMap);
        return hipdnn_test_sdk::utilities::reference_rules::acceptsSdpaBwd(types)
               && isSupportedSdpaBwdNode(*attrs, tensorMap, types.mask);
    }

    std::unique_ptr<IGpuGraphNodePlanExecutor>
        buildNodePlan(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& graph,
                      const hipdnn_flatbuffers_sdk::data_objects::Node& node) const override
    {
        const auto* attrs = node.attributes_as_SdpaBackwardAttributes();
        if(attrs == nullptr)
        {
            throw std::runtime_error("Node attributes are not of type SdpaBackwardAttributes");
        }
        const auto& tensorMap = graph.getTensorMap();
        const auto unpack = [&tensorMap](int64_t uid) {
            return hipdnn_test_sdk::detail::unpackTensorAttributes(*tensorMap.at(uid));
        };
        const auto optional = [&tensorMap](const ::flatbuffers::Optional<int64_t>& uid) {
            return GpuSdpaBwdParams::unpackOptional(uid.has_value() ? tensorMap.at(uid.value())
                                                                    : nullptr);
        };

        GpuSdpaBwdParams params;
        params.qTensor = unpack(attrs->q_tensor_uid());
        params.kTensor = unpack(attrs->k_tensor_uid());
        params.vTensor = unpack(attrs->v_tensor_uid());
        params.oTensor = unpack(attrs->o_tensor_uid());
        params.doTensor = unpack(attrs->do_tensor_uid());
        params.statsTensor = unpack(attrs->stats_tensor_uid());
        params.dqTensor = unpack(attrs->dq_tensor_uid());
        params.dkTensor = unpack(attrs->dk_tensor_uid());
        params.dvTensor = unpack(attrs->dv_tensor_uid());
        params.attnMaskTensor = optional(attrs->attn_mask_tensor_uid());
        params.dBiasTensor = optional(attrs->dbias_tensor_uid());
        params.seqLenQTensor = optional(attrs->seq_len_q_tensor_uid());
        params.seqLenKvTensor = optional(attrs->seq_len_kv_tensor_uid());
        params.dropoutMaskTensor = optional(attrs->dropout_mask_tensor_uid());
        params.dropoutScaleTensor = optional(attrs->dropout_scale_tensor_uid());
        params.dropoutScaleInvTensor = optional(attrs->dropout_scale_inv_tensor_uid());
        if(isSdpaBwdPhiloxDropoutWithDump(*attrs, tensorMap))
        {
            // The dumped keep mask is the explicit mask, with scale 1 / (1 - p) and scale_inv (1 - p).
            const auto keep = 1.0F - attrs->dropout_probability().value();
            params.dropoutMaskTensor = unpack(attrs->rng_dump_tensor_uid().value());
            params.philoxDropoutScale = 1.0F / keep;
            params.philoxDropoutScaleInv = keep;
        }
        else if(isSdpaBwdPhiloxDropoutDrawn(*attrs, tensorMap))
        {
            const auto keep = 1.0F - attrs->dropout_probability().value();
            params.philoxDraw = PhiloxDrawParams{unpack(attrs->seed_tensor_uid().value()),
                                                 unpack(attrs->offset_tensor_uid().value()),
                                                 attrs->dropout_probability().value()};
            params.philoxDropoutScale = 1.0F / keep;
            params.philoxDropoutScaleInv = keep;
        }
        params.sinkTensor = optional(attrs->sink_token_tensor_uid());
        params.dSinkTensor = optional(attrs->dsink_token_tensor_uid());

        std::optional<float> attnScaleValue;
        if(attrs->attn_scale_value().has_value())
        {
            attnScaleValue = attrs->attn_scale_value();
        }
        params.scaleTensor = hipdnn_test_sdk::detail::foldSdpaScale(
            attrs->scale_tensor_uid().has_value() ? tensorMap.at(attrs->scale_tensor_uid().value())
                                                  : nullptr,
            attnScaleValue);

        const auto band = extractDiagonalBandParams(*attrs, "GpuSdpaBwdPlan");
        params.leftBound = band.leftBound;
        params.rightBound = band.rightBound;
        params.topLeftAlignment = band.topLeftAlignment;

        params.alibi = attrs->alibi_mask();
        return std::make_unique<GpuSdpaBwdPlan>(std::move(params));
    }
};

} // namespace hipdnn_integration_tests::gpu_graph_executor::detail
