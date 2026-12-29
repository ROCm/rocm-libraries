// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "AlgorithmPlans.hpp"
#include "Fp32BackwardLaunch.hpp"
#include "compilation/KpackProgram.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>

#include <hipdnn_flatbuffers_sdk/data_objects/sdpa_backward_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_plugin_sdk/ArchMatch.hpp>
#include <hipdnn_plugin_sdk/DeviceQuery.hpp>
#include <hipdnn_plugin_sdk/PluginDeviceBuffers.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/RuntimePassByValue.hpp>

#include "device/ScopedDevice.hpp"
#include "engines/kernel_ingestor_engine/packs/SdpaGraphMatch.hpp"

namespace hip_kernel_provider::gfx1250_sdpa_engine
{
namespace
{
namespace graph = kernel_ingestor_engine::sdpa_graph;
namespace fb = hipdnn_flatbuffers_sdk::data_objects;
namespace gpu = fp32_backward;
using Tensor = fb::TensorAttributes;
using Uid = flatbuffers::Optional<int64_t>;
using Dims = std::array<int64_t, 4>;

struct Binding
{
    int64_t uid = 0;
    // For ragged data this is only the checked span within one declared batch;
    // actual origins and lengths reside in device tables and can exceed it.
    size_t bytes = 0;
    size_t alignment = 1;
    bool ragged = false;
    bool output = false;
};

struct Scalar
{
    Binding device;
    std::optional<hipdnn_plugin_sdk::ScalarOperand> host;
};

struct Problem
{
    gpu::Problem args;
    std::array<Binding, gpu::COUNT> data;
    std::array<Binding, gpu::COUNT> offsets;
    Binding qLengths;
    Binding kvLengths;
    Scalar scale;
    Scalar dropoutScale;
    Scalar dropoutScaleInv;
    Scalar seed;
    Scalar offset;
};

[[noreturn]] void badParam(const char* message)
{
    throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM, message);
}

void checkHip(hipError_t status, const char* operation)
{
    if(status != hipSuccess)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                                                       std::string(operation) + ": "
                                                           + hipGetErrorString(status));
    }
}

constexpr bool isOutput(gpu::Role role)
{
    return role == gpu::DQ || role == gpu::DK || role == gpu::DV || role == gpu::DBIAS;
}

bool isDevice(const Tensor& tensor)
{
    return !tensor.virtual_() && !hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(&tensor);
}

bool hasShape(const Tensor& tensor, const Dims& expected)
{
    const auto* dims = tensor.dims();
    return dims != nullptr && dims->size() == expected.size()
           && std::equal(dims->begin(), dims->end(), expected.begin());
}

bool readView(const Tensor& tensor, size_t firstAxis, Dims& dims, gpu::View& view)
{
    const auto* sourceDims = tensor.dims();
    const auto* strides = tensor.strides();
    if(sourceDims == nullptr || strides == nullptr || sourceDims->size() != strides->size()
       || sourceDims->empty() || sourceDims->size() > dims.size() - firstAxis)
    {
        return false;
    }
    dims.fill(1);
    for(flatbuffers::uoffset_t i = 0; i < sourceDims->size(); ++i)
    {
        const auto axis = firstAxis + i;
        dims[axis] = sourceDims->Get(i);
        const auto stride = strides->Get(i);
        if(dims[axis] <= 0 || dims[axis] > std::numeric_limits<int>::max() || stride < 0)
        {
            return false;
        }
        // Preserve a singleton sequence stride: it encodes ragged token units.
        view.stride[axis] = stride;
    }
    return true;
}

std::optional<size_t> spanBytes(const Dims& dims, const gpu::View& view, size_t bytes)
{
    int64_t elements = 1;
    for(size_t axis = 0; axis < dims.size(); ++axis)
    {
        const auto reach = graph::checkedProduct({dims[axis] - 1, view.stride[axis]});
        if(!reach || __builtin_add_overflow(elements, *reach, &elements))
        {
            return std::nullopt;
        }
    }
    if(static_cast<uint64_t>(elements) > std::numeric_limits<size_t>::max() / bytes
       || elements > std::numeric_limits<int64_t>::max() / static_cast<int64_t>(bytes))
    {
        return std::nullopt;
    }
    return static_cast<size_t>(elements) * bytes;
}

bool bindIndex(
    const Tensor* tensor, int64_t entries, bool allowInt64, Binding& binding, int64_t& stride)
{
    if(tensor == nullptr || !hasShape(*tensor, {entries, 1, 1, 1}) || !isDevice(*tensor)
       || tensor->ragged_offset_tensor_uid().has_value() || tensor->ragged_offset_multiplier() != 1
       || tensor->strides() == nullptr || tensor->strides()->size() != 4)
    {
        return false;
    }
    const auto type = tensor->data_type();
    if(type != fb::DataType::INT32 && (!allowInt64 || type != fb::DataType::INT64))
    {
        return false;
    }
    for(flatbuffers::uoffset_t axis = 0; axis < 4; ++axis)
    {
        if(tensor->strides()->Get(axis) < 0)
        {
            return false;
        }
    }
    stride = tensor->strides()->Get(0);
    if(entries > 1 && stride == 0)
    {
        return false;
    }
    const auto elementBytes = type == fb::DataType::INT64 ? sizeof(int64_t) : sizeof(int32_t);
    if(!graph::declaresAlignment(*tensor, static_cast<int64_t>(elementBytes)))
    {
        return false;
    }
    const gpu::View index{{stride, 0, 0, 0}};
    const auto bytes = spanBytes({entries, 1, 1, 1}, index, elementBytes);
    if(!bytes)
    {
        return false;
    }
    binding = {tensor->uid(), *bytes, elementBytes};
    return true;
}

bool bindView(const MatchContext& context,
              const Tensor& tensor,
              gpu::Role role,
              int64_t batch,
              Dims dims,
              Problem& problem)
{
    const bool ragged = tensor.ragged_offset_tensor_uid().has_value();
    auto& view = problem.args.views[role];
    if(!isDevice(tensor) || tensor.data_type() != fb::DataType::FLOAT
       || !graph::declaresAlignment(tensor, static_cast<int64_t>(alignof(float)))
       || (!ragged && tensor.ragged_offset_multiplier() != 1)
       || (isOutput(role) && !graph::elementsDoNotOverlap(tensor, ragged)))
    {
        return false;
    }
    if(ragged)
    {
        // RFC 0014 specifies packed sequence views only for the primaries (including Stats).
        if(role > gpu::DV || tensor.ragged_offset_multiplier() < 1 || view.stride[2] <= 0)
        {
            return false;
        }
        const auto* offset = graph::findTensor(context, *tensor.ragged_offset_tensor_uid());
        if(!bindIndex(offset, batch + 1, true, problem.offsets[role], view.offsetStride))
        {
            return false;
        }
        view.offset64 = offset->data_type() == fb::DataType::INT64;
        view.offsetMultiplier = tensor.ragged_offset_multiplier();
        view.stride[0] = 0;
        dims[0] = 1;
    }
    const auto bytes = spanBytes(dims, view, sizeof(float));
    if(!bytes)
    {
        return false;
    }
    problem.data[role] = {tensor.uid(), *bytes, alignof(float), ragged, isOutput(role)};
    return true;
}

bool bindPrimary(const MatchContext& context,
                 const Tensor* tensor,
                 gpu::Role role,
                 const Dims& expected,
                 Problem& problem)
{
    const auto requiredRank = role == gpu::LSE ? 3U : 4U;
    Dims dims;
    return tensor != nullptr && tensor->dims() != nullptr && tensor->dims()->size() >= requiredRank
           && readView(*tensor, 0, dims, problem.args.views[role]) && dims == expected
           && bindView(context, *tensor, role, expected[0], dims, problem);
}

bool bindScore(const MatchContext& context,
               Uid uid,
               gpu::Role role,
               const Dims& scoreShape,
               Dims& dims,
               Problem& problem)
{
    if(!uid.has_value())
    {
        return true;
    }
    const auto* tensor = graph::findTensor(context, *uid);
    if(tensor == nullptr || tensor->dims() == nullptr || tensor->dims()->size() > 4
       || (role == gpu::MASK && tensor->dims()->size() != 4)
       || !readView(*tensor, 4 - tensor->dims()->size(), dims, problem.args.views[role]))
    {
        return false;
    }
    for(size_t axis = 0; axis < dims.size(); ++axis)
    {
        if(dims[axis] != scoreShape[axis])
        {
            if(dims[axis] != 1 || (role == gpu::MASK && axis >= 2))
            {
                return false;
            }
            problem.args.views[role].stride[axis] = 0;
        }
    }
    return bindView(context, *tensor, role, scoreShape[0], dims, problem);
}

bool bindScalar(
    const MatchContext& context, Uid uid, bool integer, Scalar& scalar, bool* width32 = nullptr)
{
    if(!uid.has_value())
    {
        return true;
    }
    const auto* tensor = graph::findTensor(context, *uid);
    if(tensor == nullptr || tensor->virtual_() || tensor->ragged_offset_tensor_uid().has_value()
       || tensor->ragged_offset_multiplier() != 1 || tensor->dims() == nullptr
       || tensor->strides() == nullptr || tensor->dims()->empty()
       || tensor->dims()->size() != tensor->strides()->size()
       || !std::all_of(
           tensor->dims()->begin(), tensor->dims()->end(), [](auto d) { return d == 1; }))
    {
        return false;
    }
    const auto type = tensor->data_type();
    if(integer ? (type != fb::DataType::INT32 && type != fb::DataType::INT64)
               : type != fb::DataType::FLOAT)
    {
        return false;
    }
    if(width32 != nullptr)
    {
        *width32 = type == fb::DataType::INT32;
    }
    if(isDevice(*tensor))
    {
        size_t bytes = sizeof(int32_t);
        size_t alignment = alignof(int32_t);
        if(!integer)
        {
            bytes = sizeof(float);
            alignment = alignof(float);
        }
        else if(type == fb::DataType::INT64)
        {
            bytes = sizeof(int64_t);
            alignment = alignof(int64_t);
        }
        if(!graph::declaresAlignment(*tensor, static_cast<int64_t>(alignment)))
        {
            return false;
        }
        scalar.device = {*uid, bytes, alignment};
        return true;
    }
    // The SDK decodes the baked value (also for runtime-with-default), and postpones
    // reading a pure runtime host scalar until execute. A wrong union tag is malformed.
    if(tensor->value_type() != fb::TensorValue::NONE
       && ((type == fb::DataType::FLOAT && tensor->value_as_Float32Value() == nullptr)
           || (type == fb::DataType::INT32 && tensor->value_as_Int32Value() == nullptr)
           || (type == fb::DataType::INT64 && tensor->value_as_Int64Value() == nullptr)))
    {
        return false;
    }
    scalar.host
        = hipdnn_plugin_sdk::makeScalarOperand(context.graph.getTensorMap(), *uid, "SDPA scalar");
    return true;
}

bool bindDropout(const MatchContext& context, const fb::SdpaBackwardAttributes& node, Problem& p)
{
    const auto probability = node.dropout_probability();
    const auto seed = node.seed_tensor_uid();
    const auto offset = node.offset_tensor_uid();
    const auto scale = node.dropout_scale_tensor_uid();
    const auto scaleInv = node.dropout_scale_inv_tensor_uid();
    if(probability.has_value())
    {
        const float value = *probability;
        if(!std::isfinite(value) || value < 0.0F || value >= 1.0F
           || node.dropout_mask_tensor_uid().has_value() || scale.has_value()
           || scaleInv.has_value())
        {
            return false;
        }
        if(value == 0.0F)
        {
            // SEM-015: RNG state can be named, but is never read in this mode.
            return (!seed.has_value() || graph::findTensor(context, *seed) != nullptr)
                   && (!offset.has_value() || graph::findTensor(context, *offset) != nullptr);
        }
        p.args.dropoutProbability = value;
        p.args.dropoutScaleInv = 1.0F - value;
        p.args.dropoutScale = 1.0F / p.args.dropoutScaleInv;
        return seed.has_value() && offset.has_value()
               && bindScalar(context, seed, true, p.seed, &p.args.seed32)
               && bindScalar(context, offset, true, p.offset, &p.args.offset32);
    }
    if(seed.has_value() || offset.has_value())
    {
        return false;
    }
    if(node.dropout_mask_tensor_uid().has_value())
    {
        return scale.has_value() && bindScalar(context, scale, false, p.dropoutScale)
               && bindScalar(context, scaleInv, false, p.dropoutScaleInv);
    }
    return !scale.has_value() && !scaleInv.has_value();
}

bool bindBand(const fb::SdpaBackwardAttributes& node, gpu::Problem& p)
{
    const auto diag = node.diagonal_alignment();
    const bool causal = node.causal_mask();
    const bool causalBr = node.causal_mask_bottom_right();
    const auto left = node.left_bound().value_or(-1);
    auto right = node.right_bound().value_or(-1);
    if((causal && causalBr) || left == 0 || left < -1 || right < -1
       || (diag != fb::DiagonalAlignment::TOP_LEFT && diag != fb::DiagonalAlignment::BOTTOM_RIGHT))
    {
        return false;
    }
    if((causal || causalBr) && right == -1)
    {
        right = 0;
    }
    p.bottomRight = causalBr || diag == fb::DiagonalAlignment::BOTTOM_RIGHT;
    p.alibi = node.alibi_mask();
    // Both diagonal corners keep the maximum possible key distance below max(Sq, Skv).
    const int64_t maxBound = std::max(p.sq, p.sk);
    p.left = std::min(left, maxBound);
    p.right = std::min(right, maxBound);
    return !p.alibi || (p.right == 0 && !p.bottomRight);
}

bool uniqueOutputs(const Problem& p)
{
    for(const auto& output : p.data)
    {
        if(!output.output)
        {
            continue;
        }
        const auto aliases = [&](const Binding& b) { return b.bytes != 0 && b.uid == output.uid; };
        for(const auto& data : p.data)
        {
            if(&data != &output && aliases(data))
            {
                return false;
            }
        }
        for(const auto& aux : p.offsets)
        {
            if(aliases(aux))
            {
                return false;
            }
        }
        if(aliases(p.qLengths) || aliases(p.kvLengths))
        {
            return false;
        }
        for(const auto* scalar :
            {&p.scale, &p.dropoutScale, &p.dropoutScaleInv, &p.seed, &p.offset})
        {
            if(aliases(scalar->device) || (scalar->host && scalar->host->uid == output.uid))
            {
                return false;
            }
        }
    }
    return true;
}

std::optional<Problem> match(const MatchContext& context)
{
    if(hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName) != "gfx1250"
       || context.deviceProperties.warpSize != 32 || !context.graph.isValid()
       || context.graph.nodeCount() != 1 || context.graph.getGraph().is_override_shape_enabled())
    {
        return std::nullopt;
    }
    const auto& wrapper = context.graph.getNodeWrapper(0);
    if(wrapper.attributesType() != fb::NodeAttributes::SdpaBackwardAttributes
       || !graph::computesInFloat(context))
    {
        return std::nullopt;
    }
    const auto& node = wrapper.attributesAs<fb::SdpaBackwardAttributes>();
    if(node.sink_token_tensor_uid().has_value() || node.dsink_token_tensor_uid().has_value()
       || node.rng_dump_tensor_uid().has_value())
    {
        return std::nullopt;
    }
    const auto lookup = [&](int64_t uid) { return graph::findTensor(context, uid); };
    const auto* q = lookup(node.q_tensor_uid());
    const auto* k = lookup(node.k_tensor_uid());
    const auto* v = lookup(node.v_tensor_uid());
    if(q == nullptr || k == nullptr || v == nullptr || !graph::isWellFormedOperand(*q)
       || !graph::isWellFormedOperand(*k) || !graph::isWellFormedOperand(*v))
    {
        return std::nullopt;
    }

    Problem p{};
    const auto shape = graph::problemFor(*q, *k);
    const auto b = shape.batch;
    const auto h = shape.numQueryHeads;
    const auto hk = shape.numKvHeads;
    const auto hv = v->dims()->Get(graph::HEAD_AXIS);
    const auto sq = shape.seqLenQ;
    const auto sk = shape.seqLenKv;
    const auto dqk = shape.headSize;
    const auto dv = v->dims()->Get(graph::HEAD_SIZE_AXIS);
    if(h % hk != 0 || h % hv != 0 || !graph::checkedProduct({b, h, sq, sk})
       || !graph::checkedProduct({b, h, sq, dqk}) || !graph::checkedProduct({b, hk, sk, dqk})
       || !graph::checkedProduct({b, hv, sk, dv}) || !graph::checkedProduct({b, h, sq, dv}))
    {
        return std::nullopt;
    }
    const Dims qShape{b, h, sq, dqk};
    const Dims kShape{b, hk, sk, dqk};
    const Dims vShape{b, hv, sk, dv};
    const Dims oShape{b, h, sq, dv};
    const Dims lseShape{b, h, sq, 1};
    if(!bindPrimary(context, q, gpu::Q, qShape, p) || !bindPrimary(context, k, gpu::K, kShape, p)
       || !bindPrimary(context, v, gpu::V, vShape, p)
       || !bindPrimary(context, lookup(node.o_tensor_uid()), gpu::O, oShape, p)
       || !bindPrimary(context, lookup(node.do_tensor_uid()), gpu::DO, oShape, p)
       || !bindPrimary(context, lookup(node.stats_tensor_uid()), gpu::LSE, lseShape, p)
       || !bindPrimary(context, lookup(node.dq_tensor_uid()), gpu::DQ, qShape, p)
       || !bindPrimary(context, lookup(node.dk_tensor_uid()), gpu::DK, kShape, p)
       || !bindPrimary(context, lookup(node.dv_tensor_uid()), gpu::DV, vShape, p))
    {
        return std::nullopt;
    }
    p.args.batch = static_cast<int>(b);
    p.args.heads = static_cast<int>(h);
    p.args.keyHeads = static_cast<int>(hk);
    p.args.valueHeads = static_cast<int>(hv);
    p.args.sq = static_cast<int>(sq);
    p.args.sk = static_cast<int>(sk);
    p.args.dqk = static_cast<int>(dqk);
    p.args.dv = static_cast<int>(dv);

    const Dims scoreShape{b, h, sq, sk};
    Dims biasDims{};
    Dims dbiasDims{};
    Dims maskDims{};
    const auto bias = node.attn_mask_tensor_uid();
    const auto dbias = node.dbias_tensor_uid();
    if(!bindScore(context, bias, gpu::BIAS, scoreShape, biasDims, p)
       || !bindScore(context, dbias, gpu::DBIAS, scoreShape, dbiasDims, p)
       || !bindScore(context, node.dropout_mask_tensor_uid(), gpu::MASK, scoreShape, maskDims, p))
    {
        return std::nullopt;
    }
    if(dbias.has_value())
    {
        if(!bias.has_value() || dbiasDims != biasDims
           || lookup(*dbias)->dims()->size() != lookup(*bias)->dims()->size())
        {
            return std::nullopt;
        }
        p.args.dbiasBatch = static_cast<int>(dbiasDims[0]);
        p.args.dbiasHeads = static_cast<int>(dbiasDims[1]);
        p.args.dbiasQueries = static_cast<int>(dbiasDims[2]);
        p.args.dbiasKeys = static_cast<int>(dbiasDims[3]);
    }

    const auto qLengths = node.seq_len_q_tensor_uid();
    const auto kvLengths = node.seq_len_kv_tensor_uid();
    const bool ragged
        = std::any_of(p.data.begin(), p.data.end(), [](const auto& t) { return t.ragged; });
    if((node.padding_mask() && !(qLengths.has_value() && kvLengths.has_value()))
       || (!ragged && qLengths.has_value() != kvLengths.has_value())
       || (qLengths.has_value()
           && !bindIndex(lookup(*qLengths), b, false, p.qLengths, p.args.qLengthStride))
       || (kvLengths.has_value()
           && !bindIndex(lookup(*kvLengths), b, false, p.kvLengths, p.args.kvLengthStride)))
    {
        return std::nullopt;
    }
    const auto scale = node.scale_tensor_uid();
    p.args.scale = node.attn_scale_value().value_or(1.0F);
    const auto validSoftmaxScale = [](float value) {
        return std::isfinite(value)
               && std::fabs(static_cast<double>(value))
                      <= kernel_ingestor_engine::sdpa_graph::MAX_SOFTMAX_SCALE;
    };
    if((scale.has_value() && node.attn_scale_value().has_value())
       || !validSoftmaxScale(p.args.scale) || !bindScalar(context, scale, false, p.scale)
       || !bindBand(node, p.args) || !bindDropout(context, node, p) || !uniqueOutputs(p))
    {
        return std::nullopt;
    }
    if(p.scale.host)
    {
        if(const auto* bakedScale = std::get_if<float>(&p.scale.host->bakedDefault);
           bakedScale != nullptr && !validSoftmaxScale(*bakedScale))
        {
            return std::nullopt;
        }
    }
    return p;
}

struct Workspace
{
    size_t bytes = 0;
    size_t biasPartialOffset = 0; // In floats from the aligned row-Delta base.
};

Workspace selectWorkspace(const Problem& p, size_t cap)
{
    // Each payload is one float per declared query row. Both share one
    // alignment adjustment, including when the caller supplies an unaligned base.
    constexpr size_t SLACK = alignof(float) - 1;
    const auto& a = p.args;
    size_t rows = 0;
    size_t rowBytes = 0;
    size_t bytes = 0;
    if(cap == 0 || __builtin_mul_overflow(a.batch, a.heads, &rows)
       || __builtin_mul_overflow(rows, a.sq, &rows)
       || __builtin_mul_overflow(rows, sizeof(float), &rowBytes)
       || __builtin_add_overflow(rowBytes, SLACK, &bytes) || bytes > cap)
    {
        return {};
    }

    // A scalar destination reduces each dQ row in its entirety. A full
    // 1x1x1x1 score already uses the direct-store path; other broadcasts may
    // require multiple destinations per row or a segmented reduction.
    if(a.dbiasBatch == 1 && a.dbiasHeads == 1 && a.dbiasQueries == 1 && a.dbiasKeys == 1
       && (rows > 1 || a.sk > 1))
    {
        size_t combined = 0;
        if(!__builtin_add_overflow(bytes, rowBytes, &combined) && combined <= cap)
        {
            return {combined, rows};
        }
    }
    return {bytes, 0};
}

struct AddressRange
{
    uintptr_t start;
    uintptr_t end;
    bool output;
};

class DeviceBindings
{
public:
    DeviceBindings(const hipdnnPluginDeviceBuffer_t* buffers, uint32_t count)
        : _buffers(buffers)
        , _count(count)
    {
    }

    void* bind(const Binding& info)
    {
        if(info.bytes == 0)
        {
            return nullptr;
        }
        auto* ptr = hipdnn_plugin_sdk::findDeviceBuffer(info.uid, _buffers, _count).ptr;
        const auto start = reinterpret_cast<uintptr_t>(ptr);
        if(start == 0 || start % info.alignment != 0)
        {
            badParam("FP32 SDPA backward operand has a null or misaligned address");
        }
        // The variant pack has no byte count and ragged origins are asynchronous device
        // data. Check the base address and any known dense span without synchronizing;
        // the caller must keep the actual ragged footprints valid and disjoint from writes.
        const auto bytes = info.ragged ? sizeof(float) : info.bytes;
        uintptr_t end;
        if(__builtin_add_overflow(start, bytes, &end))
        {
            badParam("FP32 SDPA backward operand address range overflows");
        }
        for(size_t i = 0; i < _bound; ++i)
        {
            const auto& prior = _ranges[i];
            if((info.output || prior.output) && start < prior.end && prior.start < end)
            {
                badParam("FP32 SDPA backward gradient aliases another operand");
            }
        }
        _ranges[_bound++] = {start, end, info.output};
        return ptr;
    }

    float* bindWorkspace(void* workspace, size_t bytes) const
    {
        if(bytes == 0)
        {
            return nullptr;
        }
        const auto start = reinterpret_cast<uintptr_t>(workspace);
        uintptr_t end = 0;
        if(start == 0 || __builtin_add_overflow(start, bytes, &end))
        {
            badParam("invalid FP32 SDPA backward workspace address");
        }
        // As with the output alias checks above, callers own the full
        // disjointness guarantee for device-resolved ragged footprints.
        for(size_t i = 0; i < _bound; ++i)
        {
            const auto& prior = _ranges[i];
            if(start < prior.end && prior.start < end)
            {
                badParam("FP32 SDPA backward workspace aliases an operand");
            }
        }
        constexpr auto ALIGNMENT = alignof(float);
        const auto padding = (ALIGNMENT - start % ALIGNMENT) % ALIGNMENT;
        return reinterpret_cast<float*>(static_cast<unsigned char*>(workspace) + padding);
    }

    const float* bindFloat(const Scalar& scalar, float& value, bool validateSoftmaxScale = false)
    {
        if(scalar.host)
        {
            value = std::get<float>(
                hipdnn_plugin_sdk::resolveScalarOperand(*scalar.host, _buffers, _count));
            if(validateSoftmaxScale
               && (!std::isfinite(value)
                   || std::fabs(static_cast<double>(value))
                          > kernel_ingestor_engine::sdpa_graph::MAX_SOFTMAX_SCALE))
            {
                throw hipdnn_plugin_sdk::HipdnnPluginException(
                    HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                    "gfx1250_sdpa_grouped_bwd: runtime attention scale must be finite and within "
                    "MAX_SOFTMAX_SCALE");
            }
        }
        return static_cast<const float*>(bind(scalar.device));
    }

    const void* bindInteger(const Scalar& scalar, uint64_t& value)
    {
        if(scalar.host)
        {
            const auto resolved
                = hipdnn_plugin_sdk::resolveScalarOperand(*scalar.host, _buffers, _count);
            if(const auto* small = std::get_if<int32_t>(&resolved))
            {
                value = static_cast<uint64_t>(static_cast<int64_t>(*small));
            }
            else
            {
                value = static_cast<uint64_t>(std::get<int64_t>(resolved));
            }
        }
        return bind(scalar.device);
    }

private:
    const hipdnnPluginDeviceBuffer_t* _buffers;
    uint32_t _count;
    std::array<AddressRange, 2 * gpu::COUNT + 7> _ranges{};
    size_t _bound = 0;
};

class Fp32BackwardPlan final : public Plan
{
public:
    Fp32BackwardPlan(Problem problem,
                     int device,
                     Workspace workspace,
                     std::shared_ptr<const compilation::KpackProgram> program)
        : _problem(problem)
        , _device(device)
        , _workspace(workspace)
        , _program(std::move(program))
    {
    }

    size_t getWorkspaceSize(const Handle& /*handle*/) const override
    {
        return _workspace.bytes;
    }

    void execute(const Handle& handle,
                 const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                 uint32_t count,
                 void* workspace) const override
    {
        if(deviceBuffers == nullptr)
        {
            badParam("FP32 SDPA backward requires a variant pack");
        }
        const auto stream = handle.getStream();
        int streamDevice = -1;
        checkHip(hipdnn_plugin_sdk::getDeviceFromStream(stream, &streamDevice),
                 "query FP32 SDPA backward stream device");
        if(streamDevice != _device)
        {
            badParam("FP32 SDPA backward stream belongs to another device");
        }
        const device::ScopedDevice bind(_device);
        if(!bind.bound())
        {
            badParam("cannot bind FP32 SDPA backward execution device");
        }

        auto args = _problem.args;
        gpu::Buffers buffers{};
        DeviceBindings bindings(deviceBuffers, count);
        for(size_t role = 0; role < gpu::COUNT; ++role)
        {
            buffers.data[role] = static_cast<float*>(bindings.bind(_problem.data[role]));
            buffers.offsets[role] = bindings.bind(_problem.offsets[role]);
        }
        buffers.qLengths = static_cast<const int32_t*>(bindings.bind(_problem.qLengths));
        buffers.kvLengths = static_cast<const int32_t*>(bindings.bind(_problem.kvLengths));
        buffers.scale = bindings.bindFloat(_problem.scale, args.scale, true);
        buffers.dropoutScale = bindings.bindFloat(_problem.dropoutScale, args.dropoutScale);
        buffers.dropoutScaleInv
            = bindings.bindFloat(_problem.dropoutScaleInv, args.dropoutScaleInv);
        buffers.seed = bindings.bindInteger(_problem.seed, args.seed);
        buffers.offset = bindings.bindInteger(_problem.offset, args.offset);
        buffers.rowDelta = bindings.bindWorkspace(workspace, _workspace.bytes);
        if(_workspace.biasPartialOffset != 0)
        {
            buffers.biasPartials = buffers.rowDelta + _workspace.biasPartialOffset;
        }
        checkHip(gpu::launch(_program->module(), args, buffers, stream),
                 "launch FP32 SDPA backward");
    }

private:
    Problem _problem;
    int _device;
    Workspace _workspace;
    std::shared_ptr<const compilation::KpackProgram> _program;
};
} // namespace

std::optional<size_t> fp32FallbackWorkspace(const MatchContext& context, size_t cap)
{
    const auto problem = match(context);
    return problem ? std::optional<size_t>{selectWorkspace(*problem, cap).bytes} : std::nullopt;
}

std::optional<size_t>
    fp32BackwardWorkspaceForTier(const MatchContext& context, Fp32BackwardTier tier, size_t maxCap)
{
    const auto problem = match(context);
    if(!problem)
    {
        return std::nullopt;
    }
    if(tier == Fp32BackwardTier::SCALAR)
    {
        return size_t{0};
    }
    const auto full = selectWorkspace(*problem, maxCap);
    if(tier == Fp32BackwardTier::BIAS_PARTIALS)
    {
        return full.biasPartialOffset != 0 ? std::optional<size_t>{full.bytes} : std::nullopt;
    }
    if(full.bytes == 0)
    {
        return std::nullopt;
    }
    if(full.biasPartialOffset == 0)
    {
        return full.bytes;
    }
    const size_t rowDeltaBytes = full.bytes - full.biasPartialOffset * sizeof(float);
    return selectWorkspace(*problem, rowDeltaBytes).bytes == rowDeltaBytes
               ? std::optional<size_t>{rowDeltaBytes}
               : std::nullopt;
}

std::unique_ptr<Plan> makeFp32FallbackPlan(const MatchContext& context,
                                           size_t cap,
                                           std::shared_ptr<const compilation::KpackProgram> program)
{
    auto problem = match(context);
    if(!problem)
    {
        return nullptr;
    }
    const device::ScopedDevice bind(context.deviceId);
    if(!bind.bound())
    {
        badParam("cannot bind FP32 SDPA backward preparation device");
    }
    const auto workspace = selectWorkspace(*problem, cap);
    if(!program)
    {
        badParam("FP32 SDPA backward program is null");
    }
    checkHip(gpu::resolveKernels(program->module()), "resolve FP32 SDPA backward kernels");
    return std::make_unique<Fp32BackwardPlan>(
        *problem, context.deviceId, workspace, std::move(program));
}
} // namespace hip_kernel_provider::gfx1250_sdpa_engine
