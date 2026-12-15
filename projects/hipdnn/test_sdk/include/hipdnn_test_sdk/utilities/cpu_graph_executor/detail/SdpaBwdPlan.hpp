// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <optional>

#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/sdpa_backward_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceSdpa.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/ComputeTypeTensor.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/IGraphNodePlanBuilder.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/IGraphNodePlanExecutor.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/PlanUtils.hpp>
#include <hipdnn_test_sdk/utilities/detail/FlatbufferTensorAttributesUtils.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/SdpaRules.hpp>

namespace hipdnn_test_sdk::detail
{

/// Stats may be rank-3 [B, H, Sq] (as in the checked-in backward bundles) or rank-4 [B, H, Sq, 1];
/// the reference reads rank-4, so a rank-3 tensor gets a trailing unit dim.
inline hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT
    withTrailingUnitDim(hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT attrs)
{
    if(attrs.dims.size() == 3)
    {
        attrs.dims.push_back(1);
        attrs.strides.push_back(1);
    }
    return attrs;
}

struct SdpaBwdParams
{
    SdpaBwdParams(
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& qAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& kAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& vAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& oAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& doAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& statsAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& dqAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& dkAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& dvAttributes,
        std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> scale,
        int64_t leftBound,
        int64_t rightBound,
        bool topLeftAlignment,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* attnMaskAttributes = nullptr,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* dBiasAttributes = nullptr,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* seqLenQAttributes = nullptr,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* seqLenKvAttributes = nullptr)
        : qTensor(unpackTensorAttributes(qAttributes))
        , kTensor(unpackTensorAttributes(kAttributes))
        , vTensor(unpackTensorAttributes(vAttributes))
        , oTensor(unpackTensorAttributes(oAttributes))
        , doTensor(unpackTensorAttributes(doAttributes))
        , statsTensor(withTrailingUnitDim(unpackTensorAttributes(statsAttributes)))
        , dqTensor(unpackTensorAttributes(dqAttributes))
        , dkTensor(unpackTensorAttributes(dkAttributes))
        , dvTensor(unpackTensorAttributes(dvAttributes))
        , scaleTensor(std::move(scale))
        , leftBound(leftBound)
        , rightBound(rightBound)
        , topLeftAlignment(topLeftAlignment)
        , attnMaskTensor(attnMaskAttributes != nullptr
                             ? std::make_optional(unpackTensorAttributes(*attnMaskAttributes))
                             : std::nullopt)
        , dBiasTensor(dBiasAttributes != nullptr
                          ? std::make_optional(unpackTensorAttributes(*dBiasAttributes))
                          : std::nullopt)
        , seqLenQTensor(seqLenQAttributes != nullptr
                            ? std::make_optional(unpackTensorAttributes(*seqLenQAttributes))
                            : std::nullopt)
        , seqLenKvTensor(seqLenKvAttributes != nullptr
                             ? std::make_optional(unpackTensorAttributes(*seqLenKvAttributes))
                             : std::nullopt)
    {
    }

    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT qTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT kTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT vTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT oTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT doTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT statsTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT dqTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT dkTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT dvTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> scaleTensor;
    int64_t leftBound;
    int64_t rightBound;
    bool topLeftAlignment;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> attnMaskTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> dBiasTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> seqLenQTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> seqLenKvTensor;
    // Explicit-mask dropout (cuDNN custom dropout): mask, scale, and optional scale_inv.
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> dropoutMaskTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> dropoutScaleTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> dropoutScaleInvTensor;
    // Philox dropout checked through RNG_DUMP: dropoutMaskTensor is the rng_dump tensor, and these
    // are 1 / (1 - p) and (1 - p).
    std::optional<float> philoxDropoutScale;
    std::optional<float> philoxDropoutScaleInv;
    // Philox dropout without RNG_DUMP: the plan draws the mask; philoxDropoutScale and
    // philoxDropoutScaleInv are 1 / (1 - p) and (1 - p).
    std::optional<PhiloxDrawParams> philoxDraw;
    // Attention sink (input) and its gradient (output): FLOAT or the Q dtype [1, H, 1, 1].
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> sinkTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> dSinkTensor;
    bool alibi = false;
};

// The Q/K/V/O/dO/dQ/dK/dV and mask data types are read at run time. SDPA computes in FLOAT: the
// inputs and the mask are loaded into float copies (an operand already stored as FLOAT is used in
// place), the reference runs on those, and dQ, dK, dV and dBias are stored back in their own
// types.
class SdpaBwdPlan : public IGraphNodePlanExecutor
{
public:
    explicit SdpaBwdPlan(SdpaBwdParams&& params)
        : _params(std::move(params))
    {
    }

    std::vector<int64_t> getOutputTensorIds() const override
    {
        std::vector<int64_t> ids
            = {_params.dqTensor.uid, _params.dkTensor.uid, _params.dvTensor.uid};
        if(_params.dBiasTensor.has_value())
        {
            ids.push_back(_params.dBiasTensor->uid);
        }
        if(_params.dSinkTensor.has_value())
        {
            ids.push_back(_params.dSinkTensor->uid);
        }
        return ids;
    }

    void execute(const std::unordered_map<int64_t, void*>& variantPack) override
    {
        using FloatTensor = ComputeTypeTensor<float>;
        const auto load
            = [&variantPack](const hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT& attrs) {
                  return FloatTensor::load(attrs, variantPack.at(attrs.uid));
              };
        const auto output
            = [&variantPack](const hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT& attrs) {
                  return FloatTensor::output(attrs, variantPack.at(attrs.uid));
              };
        auto q = load(_params.qTensor);
        auto k = load(_params.kTensor);
        auto v = load(_params.vTensor);
        auto o = load(_params.oTensor);
        auto dO = load(_params.doTensor);
        auto dQ = output(_params.dqTensor);
        auto dK = output(_params.dkTensor);
        auto dV = output(_params.dvTensor);

        const auto shallowStatsTensor = createShallowTensor<float>(
            _params.statsTensor, variantPack.at(_params.statsTensor.uid));

        // Padding lengths (INT32, one per batch). Applicability guarantees both or neither.
        std::unique_ptr<hipdnn_data_sdk::utilities::TensorBase<int32_t>> shallowSeqLenQ;
        std::unique_ptr<hipdnn_data_sdk::utilities::TensorBase<int32_t>> shallowSeqLenKv;
        if(_params.seqLenQTensor.has_value() && _params.seqLenKvTensor.has_value())
        {
            shallowSeqLenQ = createShallowTensor<int32_t>(
                *_params.seqLenQTensor, variantPack.at(_params.seqLenQTensor->uid));
            shallowSeqLenKv = createShallowTensor<int32_t>(
                *_params.seqLenKvTensor, variantPack.at(_params.seqLenKvTensor->uid));
        }

        std::unique_ptr<hipdnn_data_sdk::utilities::TensorBase<float>> shallowDropoutMask;
        std::optional<float> dropoutScale;
        std::optional<float> dropoutScaleInv;
        if(_params.philoxDraw.has_value())
        {
            shallowDropoutMask = drawPhiloxKeepMask(
                _params.qTensor, _params.kTensor, *_params.philoxDraw, variantPack);
            dropoutScale = _params.philoxDropoutScale;
            dropoutScaleInv = _params.philoxDropoutScaleInv;
        }
        else if(_params.dropoutMaskTensor.has_value() && _params.philoxDropoutScale.has_value())
        {
            shallowDropoutMask = createShallowTensor<float>(
                *_params.dropoutMaskTensor, variantPack.at(_params.dropoutMaskTensor->uid));
            dropoutScale = _params.philoxDropoutScale;
            dropoutScaleInv = _params.philoxDropoutScaleInv;
        }
        else if(_params.dropoutMaskTensor.has_value() && _params.dropoutScaleTensor.has_value())
        {
            shallowDropoutMask = createShallowTensor<float>(
                *_params.dropoutMaskTensor, variantPack.at(_params.dropoutMaskTensor->uid));
            dropoutScale = resolveHostScalarOperand(
                *_params.dropoutScaleTensor, variantPack, "SDPA dropout scale");
        }
        if(_params.dropoutScaleInvTensor.has_value())
        {
            dropoutScaleInv = resolveHostScalarOperand(
                *_params.dropoutScaleInvTensor, variantPack, "SDPA dropout scale inverse");
        }

        // The additive mask is read as float; the bias gradient is written as float and stored
        // back in its own type (the mask's, by the rule).
        std::optional<FloatTensor> attnMask;
        if(_params.attnMaskTensor.has_value())
        {
            attnMask.emplace(load(*_params.attnMaskTensor));
        }
        std::optional<FloatTensor> dBias;
        if(_params.dBiasTensor.has_value())
        {
            dBias.emplace(output(*_params.dBiasTensor));
        }

        // Attention sink and its gradient: FLOAT or the Q dtype, read and written as float; a
        // sink gradient stored in the Q dtype is rounded once, at store.
        std::optional<FloatTensor> sink;
        if(_params.sinkTensor.has_value())
        {
            sink.emplace(load(*_params.sinkTensor));
        }
        std::optional<FloatTensor> dSink;
        if(_params.dSinkTensor.has_value())
        {
            dSink.emplace(output(*_params.dSinkTensor));
        }

        std::optional<float> effectiveScale;
        if(_params.scaleTensor.has_value())
        {
            effectiveScale
                = readHostFloatOperand(_params.scaleTensor.value(), variantPack, "SDPA scale");
        }

        utilities::CpuFpReferenceSdpa::
            backward<float, float, float, float, float, float, float, float, float, float>(
                q.tensor(),
                k.tensor(),
                v.tensor(),
                o.tensor(),
                dO.tensor(),
                dQ.tensor(),
                dK.tensor(),
                dV.tensor(),
                utilities::SdpaBwdOptions<float>{}
                    .setScale(effectiveScale)
                    .setLse(rawPointer(shallowStatsTensor))
                    .setMask(attnMask.has_value() ? &attnMask->tensor() : nullptr)
                    .setDBias(dBias.has_value() ? &dBias->tensor() : nullptr)
                    .setBand(_params.leftBound, _params.rightBound, _params.topLeftAlignment)
                    .setSeqLens(rawPointer(shallowSeqLenQ), rawPointer(shallowSeqLenKv))
                    .setDropout(rawPointer(shallowDropoutMask), dropoutScale, dropoutScaleInv)
                    .setSink(sink.has_value() ? &sink->tensor() : nullptr,
                             dSink.has_value() ? &dSink->tensor() : nullptr)
                    .setAlibi(_params.alibi));

        dQ.store(_params.dqTensor, variantPack.at(_params.dqTensor.uid));
        dK.store(_params.dkTensor, variantPack.at(_params.dkTensor.uid));
        dV.store(_params.dvTensor, variantPack.at(_params.dvTensor.uid));
        if(dBias.has_value())
        {
            dBias->store(_params.dBiasTensor.value(), variantPack.at(_params.dBiasTensor->uid));
        }
        if(dSink.has_value())
        {
            dSink->store(_params.dSinkTensor.value(), variantPack.at(_params.dSinkTensor->uid));
        }
    }

private:
    SdpaBwdParams _params;
};

// Applicability is the shared data-type rule (reference_rules::acceptsSdpaBwd) plus the shared
// structural gate (isSupportedSdpaBwdNode), which GpuSdpaBwdPlanBuilder also uses.
class SdpaBwdPlanBuilder : public IGraphNodePlanBuilder
{
public:
    bool isApplicable(
        const hipdnn_flatbuffers_sdk::data_objects::Node& node,
        const std::unordered_map<int64_t,
                                 const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
            tensorMap) const override
    {
        const auto* nodeAttributes = node.attributes_as_SdpaBackwardAttributes();
        if(nodeAttributes == nullptr
           || !utilities::reference_rules::sdpaBwdTensorsPresent(*nodeAttributes, tensorMap))
        {
            return false;
        }

        const auto types = utilities::reference_rules::sdpaBwdDataTypes(node, tensorMap);
        return utilities::reference_rules::acceptsSdpaBwd(types)
               && isSupportedSdpaBwdNode(
                   *nodeAttributes, tensorMap, types.mask, /*philoxDrawn=*/true);
    }

    std::unique_ptr<IGraphNodePlanExecutor>
        buildNodePlan(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& graph,
                      const hipdnn_flatbuffers_sdk::data_objects::Node& node) const override
    {
        const auto* nodeAttributes = node.attributes_as_SdpaBackwardAttributes();
        if(nodeAttributes == nullptr)
        {
            throw std::runtime_error("Node attributes are not of type SdpaBackwardAttributes");
        }

        const auto& tensorMap = graph.getTensorMap();

        std::optional<float> attnScaleValue;
        if(nodeAttributes->attn_scale_value().has_value())
        {
            attnScaleValue = nodeAttributes->attn_scale_value();
        }

        const auto* attnMaskPtr = nodeAttributes->attn_mask_tensor_uid().has_value()
                                      ? tensorMap.at(nodeAttributes->attn_mask_tensor_uid().value())
                                      : nullptr;

        const auto* scalePtr = nodeAttributes->scale_tensor_uid().has_value()
                                   ? tensorMap.at(nodeAttributes->scale_tensor_uid().value())
                                   : nullptr;
        auto scale = foldSdpaScale(scalePtr, attnScaleValue);

        auto [leftBound, rightBound, isTopLeft]
            = extractDiagonalBandParams(*nodeAttributes, "SdpaBwdPlan");

        SdpaBwdParams params(*tensorMap.at(nodeAttributes->q_tensor_uid()),
                             *tensorMap.at(nodeAttributes->k_tensor_uid()),
                             *tensorMap.at(nodeAttributes->v_tensor_uid()),
                             *tensorMap.at(nodeAttributes->o_tensor_uid()),
                             *tensorMap.at(nodeAttributes->do_tensor_uid()),
                             *tensorMap.at(nodeAttributes->stats_tensor_uid()),
                             *tensorMap.at(nodeAttributes->dq_tensor_uid()),
                             *tensorMap.at(nodeAttributes->dk_tensor_uid()),
                             *tensorMap.at(nodeAttributes->dv_tensor_uid()),
                             std::move(scale),
                             leftBound,
                             rightBound,
                             isTopLeft,
                             attnMaskPtr,
                             nodeAttributes->dbias_tensor_uid().has_value()
                                 ? tensorMap.at(nodeAttributes->dbias_tensor_uid().value())
                                 : nullptr,
                             nodeAttributes->seq_len_q_tensor_uid().has_value()
                                 ? tensorMap.at(nodeAttributes->seq_len_q_tensor_uid().value())
                                 : nullptr,
                             nodeAttributes->seq_len_kv_tensor_uid().has_value()
                                 ? tensorMap.at(nodeAttributes->seq_len_kv_tensor_uid().value())
                                 : nullptr);
        params.alibi = nodeAttributes->alibi_mask();
        for(auto [uid, field] :
            {std::pair{nodeAttributes->dropout_mask_tensor_uid(), &params.dropoutMaskTensor},
             std::pair{nodeAttributes->dropout_scale_tensor_uid(), &params.dropoutScaleTensor},
             std::pair{nodeAttributes->dropout_scale_inv_tensor_uid(),
                       &params.dropoutScaleInvTensor}})
        {
            if(uid.has_value())
            {
                *field = unpackTensorAttributes(*tensorMap.at(uid.value()));
            }
        }
        // Philox dropout checked through the engine's backward RNG_DUMP: the dump is the explicit
        // mask, with scale 1 / (1 - p) and scale_inv (1 - p) (cuDNN's composition).
        if(isSdpaBwdPhiloxDropoutWithDump(*nodeAttributes, tensorMap))
        {
            const auto keep = 1.0F - nodeAttributes->dropout_probability().value();
            params.dropoutMaskTensor = unpackTensorAttributes(
                *tensorMap.at(nodeAttributes->rng_dump_tensor_uid().value()));
            params.philoxDropoutScale = 1.0F / keep;
            params.philoxDropoutScaleInv = keep;
        }
        else if(isSdpaBwdPhiloxDropoutDrawn(*nodeAttributes, tensorMap))
        {
            const auto keep = 1.0F - nodeAttributes->dropout_probability().value();
            params.philoxDraw = PhiloxDrawParams{
                unpackTensorAttributes(*tensorMap.at(nodeAttributes->seed_tensor_uid().value())),
                unpackTensorAttributes(*tensorMap.at(nodeAttributes->offset_tensor_uid().value())),
                nodeAttributes->dropout_probability().value()};
            params.philoxDropoutScale = 1.0F / keep;
            params.philoxDropoutScaleInv = keep;
        }
        for(auto [uid, field] :
            {std::pair{nodeAttributes->sink_token_tensor_uid(), &params.sinkTensor},
             std::pair{nodeAttributes->dsink_token_tensor_uid(), &params.dSinkTensor}})
        {
            if(uid.has_value())
            {
                *field = unpackTensorAttributes(*tensorMap.at(uid.value()));
            }
        }

        return std::make_unique<SdpaBwdPlan>(std::move(params));
    }
};

} // namespace hipdnn_test_sdk::detail
