// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <array>
#include <limits>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include <hipdnn_plugin_sdk/PluginDeviceBuffers.hpp>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>
#include <hipdnn_plugin_sdk/ingestor/SymbolScope.hpp>

#include "compilation/HiprtcKernelCompiler.hpp"
#include "core/Handle.hpp"
#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "engines/kernel_ingestor_engine/IngestorPreparedDispatch.hpp"
#include "engines/kernel_ingestor_engine/LaunchKernelDefinition.hpp"
#include "engines/kernel_ingestor_engine/packs/hip_mlops/PlanUtils.hpp"

namespace hip_kernel_provider::kernel_ingestor_engine
{
namespace
{
using namespace hipdnn_plugin_sdk::ingestor;
namespace data = hipdnn_flatbuffers_sdk::data_objects;
using Uid = std::optional<int64_t>;
enum Operand : size_t
{
    X,
    ALPHA,
    ZERO,
    DY,
    Y,
    DX,
    DALPHA,
    OPERANDS
};

struct Prelu
{
    std::array<Uid, OPERANDS> uids{};
    std::array<int64_t, 5> dims{1, 1, 1, 1, 1};
    std::array<std::array<int64_t, 5>, OPERANDS> strides{};
    int64_t elements = 1;
    int64_t channels = 1;
    int64_t spatial = 1;
    bool shared = true;
    bool bakedZero = false;
    data::DataType type = data::DataType::FLOAT;
};

std::optional<Prelu> decline(const std::string& reason)
{
    HIPDNN_PLUGIN_LOG_INFO("PRelu declined: " << reason);
    return std::nullopt;
}

bool sameDims(const data::TensorAttributes& a, const data::TensorAttributes& b)
{
    return a.dims()->size() == b.dims()->size()
           && std::equal(a.dims()->begin(), a.dims()->end(), b.dims()->begin());
}

std::optional<Prelu> binding(const MatchContext& context)
{
    const auto& graph = context.graph;
    if(graph.nodeCount() != 3 && graph.nodeCount() != 6 && graph.nodeCount() != 8)
    {
        return std::nullopt;
    }
    if(graph.getGraph().is_override_shape_enabled())
    {
        return decline("override shapes are unsupported");
    }
    std::unordered_map<int64_t, const data::PointwiseAttributes*> producers;
    const data::PointwiseAttributes* compare = nullptr;
    const data::ReductionAttributes* reduction = nullptr;
    std::set<int64_t> outputs;
    for(uint32_t i = 0; i < graph.nodeCount(); ++i)
    {
        const auto& node = graph.getNodeWrapper(i);
        if(node.computeDataType() != data::DataType::FLOAT || node.attributes() == nullptr)
        {
            return decline("FLOAT compute and operation attributes are required");
        }
        int64_t output;
        if(node.attributesType() == data::NodeAttributes::PointwiseAttributes)
        {
            const auto& op = node.attributesAs<data::PointwiseAttributes>();
            if(!op.in_1_tensor_uid() || op.relu_lower_clip() || op.relu_upper_clip()
               || op.relu_lower_clip_slope() || op.swish_beta() || op.elu_alpha()
               || op.softplus_beta() || op.axis_tensor_uid())
            {
                return decline("unexpected pointwise operands or activation parameters");
            }
            if(op.operation() == data::PointwiseMode::CMP_GT && compare == nullptr
               && !op.in_2_tensor_uid())
            {
                compare = &op;
            }
            else if(op.operation() != data::PointwiseMode::MUL
                    && op.operation() != data::PointwiseMode::BINARY_SELECT)
            {
                return decline("expected one comparison, multiplies and selects");
            }
            if((op.operation() == data::PointwiseMode::BINARY_SELECT)
               != op.in_2_tensor_uid().has_value())
            {
                return decline("pointwise arity does not match mode");
            }
            output = op.out_0_tensor_uid();
            producers.emplace(output, &op);
        }
        else if(node.attributesType() == data::NodeAttributes::ReductionAttributes
                && reduction == nullptr)
        {
            reduction = &node.attributesAs<data::ReductionAttributes>();
            if(reduction->mode() != data::ReductionMode::ADD)
            {
                return decline("alpha gradient requires an ADD reduction");
            }
            output = reduction->out_tensor_uid();
        }
        else
        {
            return decline("unexpected operation");
        }
        if(!outputs.insert(output).second)
        {
            return decline("multiple producers of one tensor");
        }
    }
    if(compare == nullptr)
    {
        return decline("missing CMP_GT mask");
    }

    Prelu result;
    auto& uids = result.uids;
    uids[X] = compare->in_0_tensor_uid();
    uids[ZERO] = compare->in_1_tensor_uid();
    std::set<int64_t> consumed{compare->out_0_tensor_uid()};
    const data::PointwiseAttributes* gradient = nullptr;
    for(const auto& [output, op] : producers)
    {
        if(op->operation() != data::PointwiseMode::BINARY_SELECT)
        {
            continue;
        }
        const auto found = producers.find(*op->in_1_tensor_uid());
        if(op->in_2_tensor_uid() != compare->out_0_tensor_uid() || found == producers.end()
           || found->second->operation() != data::PointwiseMode::MUL
           || !consumed.insert(output).second || !consumed.insert(found->first).second)
        {
            return decline("select must use the shared mask and a private multiply");
        }
        const auto& mul = *found->second;
        const auto otherFactor = [&](int64_t factor) -> Uid {
            if(mul.in_0_tensor_uid() == factor)
            {
                return mul.in_1_tensor_uid();
            }
            if(mul.in_1_tensor_uid() == factor)
            {
                return mul.in_0_tensor_uid();
            }
            return std::nullopt;
        };
        if(op->in_0_tensor_uid() == uids[ZERO])
        {
            if(gradient != nullptr)
            {
                return decline("multiple alpha gradient selects");
            }
            gradient = op;
            continue;
        }
        const bool forward = op->in_0_tensor_uid() == uids[X];
        const auto alpha = otherFactor(op->in_0_tensor_uid());
        if(!alpha || (uids[ALPHA] && uids[ALPHA] != alpha) || uids[forward ? Y : DX])
        {
            return decline("inconsistent PReLU activation or gradient");
        }
        uids[ALPHA] = alpha;
        uids[forward ? Y : DX] = output;
        if(!forward)
        {
            uids[DY] = op->in_0_tensor_uid();
        }
    }
    if(uids[DX])
    {
        if(gradient == nullptr || reduction == nullptr
           || reduction->in_tensor_uid() != gradient->out_0_tensor_uid())
        {
            return decline("backward requires both dx and dalpha");
        }
        const auto& mul = *producers.at(*gradient->in_1_tensor_uid());
        if(!((mul.in_0_tensor_uid() == uids[DY] && mul.in_1_tensor_uid() == uids[X])
             || (mul.in_0_tensor_uid() == uids[X] && mul.in_1_tensor_uid() == uids[DY])))
        {
            return decline("alpha gradient must select dy*x");
        }
        uids[DALPHA] = reduction->out_tensor_uid();
        consumed.insert(*uids[DALPHA]);
    }
    else if(gradient != nullptr || reduction != nullptr || !uids[Y])
    {
        return decline("incomplete forward/backward pattern");
    }
    if(!uids[ALPHA] || consumed != outputs)
    {
        return decline("graph contains operations outside the PReLU pattern");
    }

    const auto& tensors = graph.getTensorMap();
    for(const auto& [uid, tensor] : tensors)
    {
        if(tensor == nullptr || tensor->dims() == nullptr || tensor->strides() == nullptr
           || tensor->dims()->empty() || tensor->dims()->size() > 5
           || tensor->dims()->size() != tensor->strides()->size()
           || tensor->ragged_offset_tensor_uid() || tensor->ragged_offset_multiplier() != 1
           || tensor->is_runtime_pass_by_value())
        {
            return decline("expected non-ragged rank 1-5 tensors with static shapes");
        }
        // Bound both the element count and the byte span before baking offsets into code.
        constexpr auto LIMIT = std::numeric_limits<int64_t>::max() / 4;
        int64_t count = 1;
        int64_t span = 1;
        std::vector<std::pair<int64_t, int64_t>> axes;
        for(flatbuffers::uoffset_t axis = 0; axis < tensor->dims()->size(); ++axis)
        {
            const auto dim = tensor->dims()->Get(axis);
            const auto stride = tensor->strides()->Get(axis);
            if(dim <= 0 || stride <= 0 || count > LIMIT / dim || dim - 1 > (LIMIT - span) / stride)
            {
                return decline("non-positive or overflowing dimensions/strides");
            }
            count *= dim;
            span += (dim - 1) * stride;
            if(dim > 1)
            {
                axes.emplace_back(stride, dim);
            }
        }
        std::sort(axes.begin(), axes.end());
        int64_t occupied = 1;
        for(const auto& [stride, dim] : axes)
        {
            if(stride < occupied)
            {
                return decline("overlapping tensor strides");
            }
            occupied += (dim - 1) * stride;
        }
        const auto external = std::find(uids.begin(), uids.end(), Uid(uid));
        if(external == uids.end())
        {
            if(outputs.count(uid) == 0 || !tensor->virtual_()
               || tensor->value_type() != data::TensorValue::NONE)
            {
                return decline("intermediates must be virtual, and unused tensors are unsupported");
            }
        }
        else if(tensor->virtual_())
        {
            return decline("inputs and results must be nonvirtual");
        }
    }
    for(const auto uid : uids)
    {
        if(uid && tensors.count(*uid) == 0)
        {
            return decline("missing operand tensor");
        }
    }
    for(const auto uid : outputs)
    {
        if(tensors.count(uid) == 0)
        {
            return decline("missing intermediate tensor");
        }
    }
    std::set<int64_t> external;
    for(const auto uid : uids)
    {
        if(uid && !external.insert(*uid).second)
        {
            return decline("aliased operand UIDs");
        }
    }
    for(size_t operand = X; operand <= DY; ++operand)
    {
        if(uids[operand] && outputs.count(*uids[operand]) != 0)
        {
            return decline("an input is produced by the graph");
        }
    }
    const auto& x = *tensors.at(*uids[X]);
    const auto& alpha = *tensors.at(*uids[ALPHA]);
    const auto& zero = *tensors.at(*uids[ZERO]);
    result.type = x.data_type();
    if(result.type != data::DataType::FLOAT && result.type != data::DataType::HALF
       && result.type != data::DataType::BFLOAT16)
    {
        return decline("storage must be FLOAT, HALF or BFLOAT16");
    }
    const auto rank = x.dims()->size();
    for(flatbuffers::uoffset_t axis = 0; axis < rank; ++axis)
    {
        result.dims[axis] = x.dims()->Get(axis);
        result.elements *= result.dims[axis];
        if(axis >= 2)
        {
            result.spatial *= result.dims[axis];
        }
    }
    result.channels = rank > 1 ? result.dims[1] : 1;
    result.shared = std::all_of(
        alpha.dims()->begin(), alpha.dims()->end(), [](int64_t dim) { return dim == 1; });
    if(!result.shared)
    {
        if(alpha.dims()->size() != rank)
        {
            return decline("per-channel alpha must have the input rank");
        }
        for(flatbuffers::uoffset_t axis = 0; axis < rank; ++axis)
        {
            if(alpha.dims()->Get(axis) != (axis == 1 ? result.channels : 1))
            {
                return decline("alpha must be shared or per-channel on logical axis 1");
            }
        }
    }
    if(!std::all_of(zero.dims()->begin(), zero.dims()->end(), [](int64_t dim) { return dim == 1; })
       || zero.dims()->size() > rank || alpha.dims()->size() > rank)
    {
        return decline("zero must be scalar and operands must broadcast to x");
    }
    for(const auto& [uid, tensor] : tensors)
    {
        const bool mask = uid == compare->out_0_tensor_uid();
        if(tensor->data_type() != (mask ? data::DataType::BOOLEAN : result.type))
        {
            return decline("all floating tensors must have matching storage");
        }
        if(uid != uids[ZERO] && uid != uids[ALPHA] && uid != uids[DALPHA] && !sameDims(x, *tensor))
        {
            return decline("pointwise tensors must have x's dimensions");
        }
        if(uid == uids[DALPHA] && !sameDims(alpha, *tensor))
        {
            return decline("dalpha must have alpha's dimensions");
        }
        if(tensor->value_type() != data::TensorValue::NONE)
        {
            if(uid != uids[ZERO] || tensor->value_type() != data::TensorValue::Float32Value
               || tensor->value_as_Float32Value()->value() != 0.0f)
            {
                return decline("only a baked FLOAT zero is supported");
            }
            result.bakedZero = true;
        }
    }
    for(size_t operand = 0; operand < OPERANDS; ++operand)
    {
        if(!uids[operand])
        {
            continue;
        }
        const auto& tensor = *tensors.at(*uids[operand]);
        if(operand == ALPHA || operand == DALPHA)
        {
            result.strides[operand][1] = result.shared ? 0 : tensor.strides()->Get(1);
        }
        else
        {
            std::copy(tensor.strides()->begin(),
                      tensor.strides()->end(),
                      result.strides[operand].begin());
        }
    }
    return result;
}

std::optional<BoundTokens> graphMatches(const MatchContext& context)
{
    return binding(context) ? std::optional<BoundTokens>(BoundTokens{}) : std::nullopt;
}

double score(const MatchContext& /*context*/,
             const BoundTokens& /*bound*/,
             const KernelDefinition& /*kernel*/)
{
    return 0;
}

template <typename Values>
std::string initializer(const Values& values)
{
    std::string result = "{";
    for(const auto value : values)
    {
        result += std::to_string(value) + "LL,";
    }
    return result + "}";
}

class PreparedPrelu : public IngestorPreparedDispatch
{
public:
    PreparedPrelu(Prelu inputs, std::vector<IngestorKernelCode> codes)
        : inputs(inputs)
        , codes(std::move(codes))
    {
    }
    const IngestorKernelCode& kernelCode() const override
    {
        return codes.front();
    }

    Prelu inputs;
    std::vector<IngestorKernelCode> codes;
};

class PreluDispatch : public IKernelDispatchHandler<Handle>
{
public:
    size_t workspaceBytes(const MatchContext& /*context*/,
                          const BoundTokens& /*bound*/,
                          const KernelDefinition& /*kernel*/) const override
    {
        return 0;
    }

    std::unique_ptr<PreparedDispatch> prepare(const MatchContext& context,
                                              const BoundTokens& /*bound*/,
                                              const KernelDefinition& kernel) const override
    {
        const auto inputs = binding(context);
        if(!inputs)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                                                           "invalid PReLU graph");
        }
        compilation::KernelCompileOptions options(context.deviceProperties.gcnArchName);
        options.add("PRELU_TYPE", std::string(getKernelParamTypeString(inputs->type)));
        options.add("PRELU_DIMS", initializer(inputs->dims));
        std::string strides = "{";
        for(const auto& operand : inputs->strides)
        {
            strides += initializer(operand) + ",";
        }
        options.add("PRELU_STRIDES", strides + "}");
        options.add("PRELU_ELEMENTS", inputs->elements);
        options.add("PRELU_CHANNELS", inputs->channels);
        options.add("PRELU_SPATIAL", inputs->spatial);
        options.add("PRELU_SHARED", inputs->shared);
        options.add("PRELU_BAKED_ZERO", inputs->bakedZero);
        options.add("PRELU_FORWARD", inputs->uids[Y].has_value());
        options.add("PRELU_BACKWARD", inputs->uids[DX].has_value());
        static const compilation::HiprtcKernelCompiler s_compiler;
        static compilation::KpackModuleCache s_cache;
        static const compilation::KpackKernelLoader s_loader(s_cache);
        std::vector<IngestorKernelCode> codes;
        const auto compile = [&](const std::string& entry, int64_t blocks) {
            auto code = buildIngestorKernelCode(s_compiler,
                                                s_loader,
                                                context,
                                                entryPointKernelDefinition(kernel, entry),
                                                options,
                                                {});
            code.setBlockSize(256);
            code.setGridSize(static_cast<unsigned int>(std::min<int64_t>(blocks, 65535)));
            codes.push_back(std::move(code));
        };
        compile("PreluPointwise", (inputs->elements + 255) / 256);
        if(inputs->uids[DX])
        {
            compile("PreluAlphaGradient", inputs->shared ? 1 : inputs->channels);
        }
        return std::make_unique<PreparedPrelu>(*inputs, std::move(codes));
    }

    void launch(const Handle& handle,
                const PreparedDispatch& prepared,
                const hipdnnPluginDeviceBuffer_t* buffers,
                uint32_t count,
                void* /*workspace*/) const override
    {
        const auto& plan = dynamic_cast<const PreparedPrelu&>(prepared);
        std::array<void*, OPERANDS> pointers{};
        for(size_t operand = 0; operand < OPERANDS; ++operand)
        {
            if(!plan.inputs.uids[operand] || (operand == ZERO && plan.inputs.bakedZero))
            {
                continue;
            }
            pointers[operand]
                = hipdnn_plugin_sdk::findDeviceBuffer(*plan.inputs.uids[operand], buffers, count)
                      .ptr;
            if(pointers[operand] == nullptr)
            {
                throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                                                               "null PReLU device operand");
            }
        }
        const auto stream = handle.getStream();
        plan.codes.front().kernelForStream(stream).launch(stream,
                                                          pointers[X],
                                                          pointers[ALPHA],
                                                          pointers[ZERO],
                                                          pointers[DY],
                                                          pointers[Y],
                                                          pointers[DX]);
        if(plan.inputs.uids[DX])
        {
            plan.codes.back().kernelForStream(stream).launch(
                stream, pointers[X], pointers[ZERO], pointers[DY], pointers[DALPHA]);
        }
    }
};
} // namespace

void registerHipMlopsPreluSymbols(SymbolScope<Handle>& scope)
{
    static const PreluDispatch s_dispatch;
    scope.add("hipkernel.prelu.graph_match", &graphMatches);
    scope.add("hipkernel.prelu.score", &score);
    scope.add("hipkernel.prelu.dispatch", &s_dispatch);
}
} // namespace hip_kernel_provider::kernel_ingestor_engine
#endif
