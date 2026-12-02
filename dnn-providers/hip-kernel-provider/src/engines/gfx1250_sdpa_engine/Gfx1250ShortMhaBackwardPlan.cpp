// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "AlgorithmPlans.hpp"
#include "ShortMhaBackwardLaunch.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <utility>

#include <hipdnn_plugin_sdk/ArchMatch.hpp>
#include <hipdnn_plugin_sdk/DeviceQuery.hpp>
#include <hipdnn_plugin_sdk/PluginDeviceBuffers.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>

#include "device/ScopedDevice.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaBwdCommon.hpp"

namespace hip_kernel_provider::gfx1250_sdpa_engine
{
namespace
{
namespace bwd = kernel_ingestor_engine::flydsl_sdpa_bwd;
namespace graph = kernel_ingestor_engine::sdpa_graph;
namespace short_mha = short_mha_backward;
namespace fb = hipdnn_flatbuffers_sdk::data_objects;

struct ShortMhaProblem
{
    int heads;
    float scale;
    std::array<int64_t, short_mha::COUNT> uids;
    std::array<size_t, short_mha::COUNT> bytes;
};

std::optional<ShortMhaProblem> matchShortMha(const MatchContext& context)
{
    if(hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName) != "gfx1250"
       || context.deviceProperties.warpSize != short_mha::THREADS)
    {
        return std::nullopt;
    }
    const auto matched = bwd::matchSdpaBackward(context);
    const auto* p = std::get_if<bwd::SdpaBwdProblem>(&matched);
    constexpr std::array<int64_t, 4> heads{4, 8, 16, 32};
    if(p == nullptr || p->dtype != fb::DataType::BFLOAT16 || p->batch != 1
       || std::find(heads.begin(), heads.end(), p->numHeads) == heads.end()
       || p->numKvHeads != p->numHeads || p->numVHeads != p->numHeads
       || p->seqLenQ != short_mha::SEQUENCE || p->seqLenKv != short_mha::SEQUENCE
       || p->headDimQk != short_mha::HEAD_DIM || p->headDimV != short_mha::HEAD_DIM
       || p->masked || p->alignBottomRight || p->windowLeft != bwd::NO_WINDOW
       || p->windowRight != bwd::NO_WINDOW || p->biasUid != bwd::NO_UID
       || p->dbiasUid != bwd::NO_UID || p->paddingMask || p->ragged.any() || p->dropoutP != 0
       || p->scaleSource != bwd::ScaleSource::VALUE || !std::isfinite(p->scaleValue))
    {
        return std::nullopt;
    }
    const auto& a = context.graph.getNodeWrapper(0).attributesAs<fb::SdpaBackwardAttributes>();
    if(a.seed_tensor_uid().has_value() || a.offset_tensor_uid().has_value()
       || a.dropout_mask_tensor_uid().has_value() || a.dropout_scale_tensor_uid().has_value()
       || a.dropout_scale_inv_tensor_uid().has_value() || a.seq_len_q_tensor_uid().has_value()
       || a.seq_len_kv_tensor_uid().has_value() || a.attn_mask_tensor_uid().has_value()
       || a.dbias_tensor_uid().has_value())
    {
        return std::nullopt;
    }
    ShortMhaProblem problem{
        static_cast<int>(p->numHeads), p->scaleValue,
        {a.q_tensor_uid(), a.k_tensor_uid(), a.v_tensor_uid(), a.o_tensor_uid(),
         a.do_tensor_uid(), a.stats_tensor_uid(), a.dq_tensor_uid(), a.dk_tensor_uid(),
         a.dv_tensor_uid()}, {}};
    auto sorted = problem.uids;
    std::sort(sorted.begin(), sorted.end());
    if(sorted.front() == bwd::NO_UID
       || std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end())
    {
        return std::nullopt;
    }
    for(size_t i = 0; i < problem.uids.size(); ++i)
    {
        const auto* tensor = graph::findTensor(context, problem.uids[i]);
        if(tensor == nullptr || !graph::isWellFormedOperand(*tensor)
           || tensor->ragged_offset_tensor_uid().has_value())
        {
            return std::nullopt;
        }
        // No independent layout expansion: every BF16 operand is token-major,
        // and saved LSE is precisely the head-major plane used by the prototype.
        const auto* strides = tensor->strides();
        if(i == short_mha::LSE)
        {
            if(strides->Get(1) != short_mha::SEQUENCE || strides->Get(2) != 1)
            {
                return std::nullopt;
            }
            problem.bytes[i] = static_cast<size_t>(p->numHeads * short_mha::SEQUENCE) * sizeof(float);
        }
        else
        {
            if(!graph::hasBshdStrides(*tensor))
            {
                return std::nullopt;
            }
            problem.bytes[i] = static_cast<size_t>(p->numHeads * short_mha::SEQUENCE
                                                    * short_mha::HEAD_DIM) * sizeof(uint16_t);
        }
    }
    return problem;
}

[[noreturn]] void badParam(const char* message)
{
    throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM, message);
}

void checkHip(hipError_t status, const char* operation)
{
    if(status != hipSuccess)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR, std::string(operation) + ": " + hipGetErrorString(status));
    }
}

class ShortMhaPlan final : public Plan
{
public:
    ShortMhaPlan(ShortMhaProblem problem, int device)
        : _problem(std::move(problem)), _device(device)
    {
    }

    size_t getWorkspaceSize(const Handle&) const override { return 0; }

    void execute(const Handle& handle,
                 const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                 uint32_t count,
                 void*) const override
    {
        if(deviceBuffers == nullptr)
        {
            badParam("short MHA backward requires a variant pack");
        }
        short_mha::Buffers buffers{};
        std::array<uintptr_t, short_mha::COUNT> starts{}, ends{};
        const auto isOutput = [](size_t i) { return i >= short_mha::DQ; };
        for(size_t i = 0; i < _problem.uids.size(); ++i)
        {
            buffers.data[i]
                = hipdnn_plugin_sdk::findDeviceBuffer(_problem.uids[i], deviceBuffers, count).ptr;
            starts[i] = reinterpret_cast<uintptr_t>(buffers.data[i]);
            const auto alignment = i == short_mha::LSE ? alignof(float) : size_t{16};
            if(starts[i] == 0 || starts[i] % alignment != 0
               || __builtin_add_overflow(starts[i], _problem.bytes[i], &ends[i]))
            {
                badParam("invalid short MHA backward operand address");
            }
            for(size_t j = 0; j < i; ++j)
            {
                if((isOutput(i) || isOutput(j)) && starts[i] < ends[j] && starts[j] < ends[i])
                {
                    badParam("short MHA backward gradient aliases another operand");
                }
            }
        }
        const auto stream = handle.getStream();
        int streamDevice = -1;
        checkHip(hipdnn_plugin_sdk::getDeviceFromStream(stream, &streamDevice),
                 "query short MHA backward stream device");
        if(streamDevice != _device)
        {
            badParam("short MHA backward stream belongs to another device");
        }
        const device::ScopedDevice bind(_device);
        if(!bind.bound())
        {
            badParam("cannot bind short MHA backward execution device");
        }
        checkHip(short_mha::launch(stream, _problem.heads, _problem.scale, buffers),
                 "launch short MHA backward");
    }

private:
    ShortMhaProblem _problem;
    int _device;
};
} // namespace

std::optional<size_t> shortMhaBackwardWorkspace(const MatchContext& context)
{
    return matchShortMha(context) ? std::optional<size_t>{0} : std::nullopt;
}

std::unique_ptr<Plan> makeShortMhaBackwardPlan(const MatchContext& context)
{
    auto problem = matchShortMha(context);
    if(!problem)
    {
        return nullptr;
    }
    const device::ScopedDevice bind(context.deviceId);
    if(!bind.bound())
    {
        badParam("cannot bind short MHA backward preparation device");
    }
    checkHip(short_mha::resolveKernels(problem->heads), "resolve short MHA backward kernel");
    return std::make_unique<ShortMhaPlan>(std::move(*problem), context.deviceId);
}
} // namespace hip_kernel_provider::gfx1250_sdpa_engine
