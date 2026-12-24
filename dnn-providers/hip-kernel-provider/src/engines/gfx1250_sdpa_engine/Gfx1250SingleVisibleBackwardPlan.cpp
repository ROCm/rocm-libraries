// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "AlgorithmPlans.hpp"
#include "SingleVisibleBackwardLaunch.hpp"
#include "compilation/KpackProgram.hpp"
#include "device/ScopedDevice.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

#include <hipdnn_plugin_sdk/ArchMatch.hpp>
#include <hipdnn_plugin_sdk/DeviceQuery.hpp>
#include <hipdnn_plugin_sdk/PluginDeviceBuffers.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>

#include "engines/kernel_ingestor_engine/packs/FlydslSdpaBwdCommon.hpp"
#include "engines/kernel_ingestor_engine/packs/SdpaGraphMatch.hpp"

namespace hip_kernel_provider::gfx1250_sdpa_engine
{
namespace
{
namespace bwd = kernel_ingestor_engine::flydsl_sdpa_bwd;
namespace dense_sdpa = kernel_ingestor_engine::sdpa_graph;
namespace fb = hipdnn_flatbuffers_sdk::data_objects;
namespace single = single_visible_backward;

constexpr int LANES_PER_WAVE = 32;
constexpr int64_t MAX_BATCH_GRID = 65535;

[[noreturn]] void badParam(const char* message)
{
    throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                                                   std::string("gfx1250 SDPA: ") + message);
}

void checkHip(hipError_t status, const char* context)
{
    if(status != hipSuccess)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                                                       std::string("gfx1250 SDPA: ") + context
                                                           + ": " + hipGetErrorString(status));
    }
}

struct SingleVisibleProblem
{
    single::Geometry g;
    std::array<int64_t, single::COUNT> uids;
    std::array<size_t, single::COUNT> bytes;
};

std::optional<SingleVisibleProblem> matchSingleVisible(const MatchContext& context)
{
    const auto& props = context.deviceProperties;
    if(hipdnn_plugin_sdk::stripArchFeatures(props.gcnArchName) != "gfx1250"
       || props.warpSize != LANES_PER_WAVE || !context.graph.isValid()
       || context.graph.nodeCount() != 1 || context.graph.getGraph().is_override_shape_enabled())
    {
        return std::nullopt;
    }
    const auto& wrapper = context.graph.getNodeWrapper(0);
    if(wrapper.attributesType() != fb::NodeAttributes::SdpaBackwardAttributes
       || !dense_sdpa::computesInFloat(context))
    {
        return std::nullopt;
    }
    const auto& a = wrapper.attributesAs<fb::SdpaBackwardAttributes>();
    const auto left = a.left_bound().value_or(-1);
    const auto right = a.right_bound().value_or(-1);
    const auto scale = a.attn_scale_value().value_or(1.0F);
    if(a.diagonal_alignment() != fb::DiagonalAlignment::TOP_LEFT || a.causal_mask_bottom_right()
       || left != -1 || (right != 0 && (right != -1 || !a.causal_mask())) || a.alibi_mask()
       || a.scale_tensor_uid().has_value() || !std::isfinite(scale)
       || std::fabs(static_cast<double>(scale)) > dense_sdpa::MAX_SOFTMAX_SCALE
       || a.attn_mask_tensor_uid().has_value() || a.dbias_tensor_uid().has_value()
       || a.dropout_probability().value_or(0.0F) != 0.0F || a.seed_tensor_uid().has_value()
       || a.offset_tensor_uid().has_value() || a.dropout_mask_tensor_uid().has_value()
       || a.dropout_scale_tensor_uid().has_value() || a.dropout_scale_inv_tensor_uid().has_value()
       || a.sink_token_tensor_uid().has_value() || a.dsink_token_tensor_uid().has_value()
       || a.rng_dump_tensor_uid().has_value())
    {
        return std::nullopt;
    }
    const bool padded = a.padding_mask();
    if(a.seq_len_q_tensor_uid().has_value() != padded
       || a.seq_len_kv_tensor_uid().has_value() != padded)
    {
        return std::nullopt;
    }

    const auto* q = dense_sdpa::findTensor(context, a.q_tensor_uid());
    const auto* k = dense_sdpa::findTensor(context, a.k_tensor_uid());
    if(q == nullptr || k == nullptr || !dense_sdpa::isWellFormedOperand(*q)
       || !dense_sdpa::isWellFormedOperand(*k))
    {
        return std::nullopt;
    }
    const auto shape = dense_sdpa::problemFor(*q, *k);
    const bool measuredPaddedMha
        = shape.batch == 4 && shape.numQueryHeads == 9 && shape.numKvHeads == shape.numQueryHeads
          && shape.seqLenKv == 147 && shape.headSize == single::PADDED_WIDTH;
    const bool denseGqa
        = shape.headSize == single::DQK && shape.numKvHeads == 1 && shape.numQueryHeads >= 2
          && shape.numQueryHeads <= single::MAX_QUERY_HEADS && shape.batch <= MAX_BATCH_GRID
          && shape.seqLenKv <= std::numeric_limits<int>::max();
    if(shape.dataType != fb::DataType::BFLOAT16 || shape.seqLenQ != 1
       || !(padded ? measuredPaddedMha : denseGqa))
    {
        return std::nullopt;
    }
    SingleVisibleProblem problem{{static_cast<int>(shape.batch),
                                  static_cast<int>(shape.numQueryHeads),
                                  static_cast<int>(shape.seqLenKv),
                                  scale,
                                  padded},
                                 {a.q_tensor_uid(),
                                  a.k_tensor_uid(),
                                  a.v_tensor_uid(),
                                  a.o_tensor_uid(),
                                  a.do_tensor_uid(),
                                  a.stats_tensor_uid(),
                                  a.dq_tensor_uid(),
                                  a.dk_tensor_uid(),
                                  a.dv_tensor_uid(),
                                  a.seq_len_q_tensor_uid().value_or(bwd::NO_UID),
                                  a.seq_len_kv_tensor_uid().value_or(bwd::NO_UID)},
                                 {}};
    const size_t count = padded ? single::COUNT : single::DENSE_COUNT;
    auto sorted = problem.uids;
    const auto end = sorted.begin() + static_cast<std::ptrdiff_t>(count);
    std::sort(sorted.begin(), end);
    if(std::adjacent_find(sorted.begin(), end) != end)
    {
        return std::nullopt;
    }

    using Dims = std::array<int64_t, 4>;
    const auto b = shape.batch;
    const auto h = shape.numQueryHeads;
    const auto s = shape.seqLenKv;
    const auto dqk = padded ? single::PADDED_WIDTH : single::DQK;
    const auto dv = padded ? single::PADDED_WIDTH : single::DV_WIDTH;
    const Dims query{b, h, 1, dqk};
    const Dims key{b, shape.numKvHeads, s, dqk};
    const Dims value{b, shape.numKvHeads, s, dv};
    const Dims output{b, h, 1, dv};
    const Dims stats{b, h, 1, 1};
    const Dims lengths{b, 1, 1, 1};
    const std::array<Dims, single::COUNT> dims{
        query, key, value, output, output, stats, query, key, value, lengths, lengths};
    for(size_t i = 0; i < count; ++i)
    {
        const auto* tensor = dense_sdpa::findTensor(context, problem.uids[i]);
        const bool length = i >= single::Q_LENGTH;
        fb::DataType type = fb::DataType::BFLOAT16;
        if(length)
        {
            type = fb::DataType::INT32;
        }
        else if(i == single::LSE)
        {
            type = fb::DataType::FLOAT;
        }
        const int64_t requiredAlign = (length || i == single::LSE) ? 4 : 2;
        if(problem.uids[i] == bwd::NO_UID || tensor == nullptr || tensor->data_type() != type
           || !dense_sdpa::isWellFormedOperand(*tensor)
           || tensor->ragged_offset_tensor_uid().has_value()
           || tensor->ragged_offset_multiplier() != 1
           || !dense_sdpa::declaresAlignment(*tensor, requiredAlign)
           || !std::equal(dims[i].begin(), dims[i].end(), tensor->dims()->begin())
           || !dense_sdpa::hasBshdStrides(*tensor)
           || std::any_of(tensor->strides()->begin(), tensor->strides()->end(), [](int64_t stride) {
                  return stride < 0;
              }))
        {
            return std::nullopt;
        }
        const auto [batches, heads, seq, width] = dims[i];
        const auto elements = dense_sdpa::checkedProduct({batches, heads, seq, width});
        size_t elementBytes = sizeof(uint16_t);
        if(length)
        {
            elementBytes = sizeof(int32_t);
        }
        else if(i == single::LSE)
        {
            elementBytes = sizeof(float);
        }
        constexpr auto MAX_SPAN = static_cast<size_t>(std::numeric_limits<std::ptrdiff_t>::max());
        if(!elements || static_cast<uint64_t>(*elements) > MAX_SPAN / elementBytes)
        {
            return std::nullopt;
        }
        problem.bytes[i] = static_cast<size_t>(*elements) * elementBytes;
    }
    return problem;
}

class SingleVisiblePlan final : public Plan
{
public:
    SingleVisiblePlan(SingleVisibleProblem problem,
                      int device,
                      std::shared_ptr<const compilation::KpackProgram> program)
        : _problem(problem)
        , _device(device)
        , _program(std::move(program))
    {
    }

    size_t getWorkspaceSize(const Handle& /*handle*/) const override
    {
        return 0;
    }

    void execute(const Handle& handle,
                 const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                 uint32_t count,
                 void* /*workspace*/) const override
    {
        if(deviceBuffers == nullptr)
        {
            badParam("one-visible-key backward requires a variant pack");
        }
        single::Buffers buffers{};
        std::array<uintptr_t, single::COUNT> starts{};
        std::array<uintptr_t, single::COUNT> ends{};
        const size_t operands = _problem.g.paddedMha ? single::COUNT : single::DENSE_COUNT;
        const auto isOutput = [](size_t i) { return i >= single::DQ && i <= single::DV; };
        for(size_t i = 0; i < operands; ++i)
        {
            buffers.data[i]
                = hipdnn_plugin_sdk::findDeviceBuffer(_problem.uids[i], deviceBuffers, count).ptr;
            starts[i] = reinterpret_cast<uintptr_t>(buffers.data[i]);
            size_t alignment = alignof(uint16_t);
            if(i >= single::Q_LENGTH)
            {
                alignment = alignof(int32_t);
            }
            else if(i == single::LSE)
            {
                alignment = alignof(float);
            }
            if(starts[i] == 0 || starts[i] % alignment != 0
               || __builtin_add_overflow(starts[i], _problem.bytes[i], &ends[i]))
            {
                badParam("invalid one-visible-key backward operand address");
            }
            for(size_t j = 0; j < i; ++j)
            {
                if((isOutput(i) || isOutput(j)) && starts[i] < ends[j] && starts[j] < ends[i])
                {
                    badParam("one-visible-key backward gradient aliases another operand");
                }
            }
        }

        const auto stream = handle.getStream();
        int streamDevice = -1;
        checkHip(hipdnn_plugin_sdk::getDeviceFromStream(stream, &streamDevice),
                 "query one-visible-key backward stream device");
        if(streamDevice != _device)
        {
            badParam("one-visible-key backward stream belongs to another device");
        }
        const device::ScopedDevice bind(_device);
        if(!bind.bound())
        {
            badParam("cannot bind one-visible-key backward execution device");
        }
        checkHip(single::launch(_program->module(), stream, _problem.g, buffers),
                 "launch one-visible-key backward");
    }

private:
    SingleVisibleProblem _problem;
    int _device;
    std::shared_ptr<const compilation::KpackProgram> _program;
};
} // namespace

std::optional<BackwardPreview> previewBackward(const MatchContext& context, size_t cap)
{
    if(const auto bytes = shortMhaBackwardWorkspace(context); bytes && *bytes <= cap)
    {
        return BackwardPreview{BackwardTier::SHORT_MHA, *bytes};
    }
    if(const auto problem = matchSingleVisible(context))
    {
        return BackwardPreview{problem->g.paddedMha ? BackwardTier::PADDED_SINGLE_VISIBLE_KEY
                                                    : BackwardTier::SINGLE_VISIBLE_KEY,
                               0};
    }
    const auto bytes = fp32FallbackWorkspace(context, cap);
    if(!bytes)
    {
        return std::nullopt;
    }
    return BackwardPreview{*bytes == 0 ? BackwardTier::SCALAR : BackwardTier::ROW_DELTA, *bytes};
}

bool matchSingleVisibleBackward(const MatchContext& context)
{
    return matchSingleVisible(context).has_value();
}

std::unique_ptr<Plan>
    makeSingleVisibleBackwardPlan(const MatchContext& context,
                                  std::shared_ptr<const compilation::KpackProgram> program)
{
    const auto problem = matchSingleVisible(context);
    if(!problem)
    {
        return nullptr;
    }
    const device::ScopedDevice bind(context.deviceId);
    if(!bind.bound())
    {
        badParam("cannot bind one-visible-key backward preparation device");
    }
    if(!program)
    {
        badParam("one-visible-key backward program is null");
    }
    checkHip(single::resolveKernels(program->module(), problem->g),
             "resolve one-visible-key backward kernels");
    return std::make_unique<SingleVisiblePlan>(*problem, context.deviceId, std::move(program));
}

} // namespace hip_kernel_provider::gfx1250_sdpa_engine
