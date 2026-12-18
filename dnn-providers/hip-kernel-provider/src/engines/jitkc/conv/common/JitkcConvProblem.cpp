// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include <hipdnn_flatbuffers_sdk/data_objects/convolution_bwd_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/convolution_fwd_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/convolution_wrw_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>

#include "engines/jitkc/conv/common/ConvComputeType.hpp"
#include "engines/kernel_ingestor_engine/packs/PackFeatures.hpp"

namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv
{

namespace
{

namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;
using hipdnn_plugin_sdk::ingestor::MatchContext;
using pack_features::checkedMultiply;
using pack_features::checkedProduct;

constexpr size_t MIN_RANK = 3;
constexpr size_t MAX_RANK = 5;

/// A validated operand: rank 3 to 5, every extent positive, every stride non-negative.
struct Operand
{
    const flatbuffers::Vector<int64_t>& dims;
    const flatbuffers::Vector<int64_t>& strides;
    data_objects::DataType dataType;
};

/// The node fields the three convolution attribute tables share.
struct ConvFields
{
    ConvOperands operands;
    int64_t writtenUid = 0;
    uint32_t nodeIndex = 0;
    ConvEpilogue epilogue;
    const flatbuffers::Vector<int64_t>* prePadding = nullptr;
    const flatbuffers::Vector<int64_t>* postPadding = nullptr;
    const flatbuffers::Vector<int64_t>* stride = nullptr;
    const flatbuffers::Vector<int64_t>* dilation = nullptr;
    data_objects::ConvMode mode = data_objects::ConvMode::UNSET;
};

template <typename Attributes>
ConvFields commonFields(const Attributes& attributes)
{
    ConvFields fields;
    fields.prePadding = attributes.pre_padding();
    fields.postPadding = attributes.post_padding();
    fields.stride = attributes.stride();
    fields.dilation = attributes.dilation();
    fields.mode = attributes.conv_mode();
    return fields;
}

/// Sets @p why (when given) and returns nullopt.
template <typename T>
std::optional<T> decline(std::string* why, const std::string& reason)
{
    if(why != nullptr)
    {
        *why = reason;
    }
    return std::nullopt;
}

/// The graph's one ConvolutionFwd node, or nullopt (the reason in @p why) for none or several.
std::optional<uint32_t> forwardNodeIndex(const MatchContext& context, std::string* why)
{
    std::optional<uint32_t> found;
    for(uint32_t i = 0; i < context.graph.nodeCount(); ++i)
    {
        if(context.graph.getNodeWrapper(i).attributesType()
           == data_objects::NodeAttributes::ConvolutionFwdAttributes)
        {
            if(found.has_value())
            {
                return decline<uint32_t>(why, "two convolution nodes");
            }
            found = i;
        }
    }
    if(!found.has_value())
    {
        return decline<uint32_t>(why, "no convolution node of direction FWD");
    }
    return found;
}

/// The forward node's fields; with a chain after it, y is the chain's output.
std::optional<ConvFields>
    forwardFields(const MatchContext& context, uint32_t index, std::string* why)
{
    const auto& node = context.graph.getNodeWrapper(index);
    const auto& a = node.attributesAs<data_objects::ConvolutionFwdAttributes>();
    auto fields = commonFields(a);
    fields.nodeIndex = index;
    fields.operands = {a.x_tensor_uid(), a.w_tensor_uid(), a.y_tensor_uid()};
    fields.writtenUid = a.y_tensor_uid();
    if(context.graph.nodeCount() == 1)
    {
        return fields;
    }
    const auto& tensors = context.graph.getTensorMap();
    const auto convY = tensors.find(a.y_tensor_uid());
    if(convY == tensors.end() || convY->second == nullptr || convY->second->dims() == nullptr)
    {
        return decline<ConvFields>(why, "the convolution's y is missing");
    }
    const std::vector<int64_t> dims(convY->second->dims()->begin(), convY->second->dims()->end());
    auto epilogue = parseConvEpilogue(context, index, a.y_tensor_uid(), dims, why);
    if(!epilogue.has_value())
    {
        return std::nullopt;
    }
    fields.operands.y = epilogue->outputUid;
    fields.writtenUid = epilogue->outputUid;
    fields.epilogue = std::move(*epilogue);
    return fields;
}

std::optional<ConvFields> convFields(const MatchContext& context,
                                     ConvDirection direction,
                                     bool acceptEpilogue,
                                     std::string* why)
{
    // Shapes fixed at plan build (an override-shape graph changes them at execute).
    if(context.graph.getGraph().is_override_shape_enabled())
    {
        return decline<ConvFields>(why, "override shapes");
    }
    // One node, or a forward node with a pointwise chain when the engine takes epilogues.
    if(acceptEpilogue && direction == ConvDirection::FORWARD)
    {
        const auto index = forwardNodeIndex(context, why);
        return index.has_value() ? forwardFields(context, *index, why) : std::nullopt;
    }
    if(context.graph.nodeCount() != 1)
    {
        return decline<ConvFields>(why, "the graph is not exactly one node");
    }
    const auto& node = context.graph.getNodeWrapper(0);
    switch(direction)
    {
    case ConvDirection::FORWARD:
    {
        if(node.attributesType() != data_objects::NodeAttributes::ConvolutionFwdAttributes)
        {
            break;
        }
        return forwardFields(context, 0, why);
    }
    case ConvDirection::BACKWARD_DATA:
    {
        if(node.attributesType() != data_objects::NodeAttributes::ConvolutionBwdAttributes)
        {
            break;
        }
        const auto& a = node.attributesAs<data_objects::ConvolutionBwdAttributes>();
        auto fields = commonFields(a);
        fields.operands = {a.dx_tensor_uid(), a.w_tensor_uid(), a.dy_tensor_uid()};
        fields.writtenUid = a.dx_tensor_uid();
        return fields;
    }
    case ConvDirection::BACKWARD_WEIGHTS:
    {
        if(node.attributesType() != data_objects::NodeAttributes::ConvolutionWrwAttributes)
        {
            break;
        }
        const auto& a = node.attributesAs<data_objects::ConvolutionWrwAttributes>();
        auto fields = commonFields(a);
        fields.operands = {a.x_tensor_uid(), a.dw_tensor_uid(), a.dy_tensor_uid()};
        fields.writtenUid = a.dw_tensor_uid();
        return fields;
    }
    default:
        break;
    }
    return decline<ConvFields>(why,
                               std::string("the node is not a convolution of direction ")
                                   + std::string(directionName(direction)));
}

int64_t elementBytes(data_objects::DataType dataType)
{
    return dataType == data_objects::DataType::FLOAT ? 4 : 2;
}

std::optional<Operand>
    deviceOperand(const MatchContext& context, int64_t uid, const char* role, std::string* why)
{
    const auto& tensors = context.graph.getTensorMap();
    const auto found = tensors.find(uid);
    if(found == tensors.end() || found->second == nullptr)
    {
        return decline<Operand>(why, std::string(role) + " is missing");
    }
    const auto& tensor = *found->second;
    if(tensor.virtual_() || tensor.is_runtime_pass_by_value()
       || hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(&tensor)
       || tensor.ragged_offset_tensor_uid().has_value() || tensor.ragged_offset_multiplier() != 1)
    {
        return decline<Operand>(
            why, std::string(role) + " is not device memory (virtual, pass-by-value or ragged)");
    }
    const auto dataType = tensor.data_type();
    if(jitkcDataTypeName(dataType).empty())
    {
        return decline<Operand>(why, std::string(role) + " is not fp32, fp16 or bf16");
    }
    // One scalar access per element: a pointer less aligned than an element is not served.
    if(tensor.alignment() < elementBytes(dataType))
    {
        return decline<Operand>(why, std::string(role) + " is aligned to less than an element");
    }
    const auto* dims = tensor.dims();
    const auto* strides = tensor.strides();
    if(dims == nullptr || strides == nullptr || dims->size() != strides->size()
       || dims->size() < MIN_RANK || dims->size() > MAX_RANK)
    {
        return decline<Operand>(why,
                                std::string(role) + " is not rank 3 to 5 with one stride an axis");
    }
    const Operand operand{*dims, *strides, dataType};
    for(flatbuffers::uoffset_t axis = 0; axis < operand.dims.size(); ++axis)
    {
        if(operand.dims[axis] < 1 || operand.strides[axis] < 0)
        {
            return decline<Operand>(why,
                                    std::string(role) + " has an empty axis or a negative stride");
        }
    }
    return operand;
}

/// True when no two elements share an address: one writer per element, so an overlap races.
bool hasDistinctElements(const Operand& operand)
{
    std::array<flatbuffers::uoffset_t, MAX_RANK> axes{};
    size_t count = 0;
    for(flatbuffers::uoffset_t axis = 0; axis < operand.dims.size(); ++axis)
    {
        if(operand.dims[axis] > 1)
        {
            axes.at(count++) = axis;
        }
    }
    std::sort(axes.begin(),
              axes.begin() + static_cast<std::ptrdiff_t>(count),
              [&operand](flatbuffers::uoffset_t lhs, flatbuffers::uoffset_t rhs) {
                  return operand.strides[lhs] < operand.strides[rhs];
              });
    int64_t span = 1;
    for(size_t i = 0; i < count; ++i)
    {
        const auto axis = axes.at(i);
        if(operand.strides[axis] < span)
        {
            return false;
        }
        const auto next = checkedMultiply(operand.strides[axis], operand.dims[axis]);
        if(!next.has_value())
        {
            return false;
        }
        span = *next;
    }
    return true;
}

const flatbuffers::Vector<int64_t>*
    convParameter(const flatbuffers::Vector<int64_t>* values, size_t size, int64_t minimum)
{
    if(values == nullptr || values->size() != size)
    {
        return nullptr;
    }
    for(const auto value : *values)
    {
        if(value < minimum)
        {
            return nullptr;
        }
    }
    return values;
}

/// The output extent of one axis, or nullopt when the dilated filter does not fit the padded input.
std::optional<int64_t> outputExtent(
    int64_t input, int64_t filter, int64_t prePad, int64_t postPad, int64_t stride, int64_t dil)
{
    int64_t reach = 0;
    if(filter > 1)
    {
        const auto product = checkedMultiply(dil, filter - 1);
        if(!product.has_value())
        {
            return std::nullopt;
        }
        reach = *product;
    }
    int64_t padded = 0;
    if(__builtin_add_overflow(input, prePad, &padded)
       || __builtin_add_overflow(padded, postPad, &padded))
    {
        return std::nullopt;
    }
    const int64_t span = padded - reach - 1;
    if(span < 0)
    {
        return std::nullopt;
    }
    return span / stride + 1;
}

/// (n, c, spatial...) strides padded to (n, c, d, h, w) with stride 0 on the missing axes.
Strides paddedStrides(const Operand& operand, int64_t spatialRank)
{
    Strides strides{};
    strides[0] = operand.strides[0];
    strides[1] = operand.strides[1];
    const size_t missing = SPATIAL_DIMS - static_cast<size_t>(spatialRank);
    for(size_t axis = 0; axis < SPATIAL_DIMS; ++axis)
    {
        strides.at(2 + axis)
            = axis < missing
                  ? 0
                  : operand.strides[static_cast<flatbuffers::uoffset_t>(2 + axis - missing)];
    }
    return strides;
}

std::optional<int64_t> product(const Spatial& values)
{
    return checkedProduct({values[0], values[1], values[2]});
}

} // namespace

bool sizesFitInt32(const ConvProblem& problem)
{
    constexpr int64_t MAX = std::numeric_limits<int32_t>::max();
    const auto fits = [](int64_t value) { return value >= 0 && value <= MAX; };
    if(!fits(problem.n) || !fits(problem.c) || !fits(problem.k) || !fits(problem.groups))
    {
        return false;
    }
    for(const Spatial* values : {&problem.in,
                                 &problem.out,
                                 &problem.filter,
                                 &problem.prePadding,
                                 &problem.postPadding,
                                 &problem.stride,
                                 &problem.dilation})
    {
        if(!std::all_of(values->begin(), values->end(), fits))
        {
            return false;
        }
    }
    return true;
}

bool offsetsFitInt32(const ConvProblem& problem)
{
    constexpr int64_t MAX = std::numeric_limits<int32_t>::max();
    const auto largest = [](const std::array<int64_t, TENSOR_DIMS>& dims, const Strides& strides) {
        int64_t offset = 0;
        for(size_t axis = 0; axis < TENSOR_DIMS; ++axis)
        {
            // checkedMultiply refuses a zero factor: an extent of 1 or a stride of 0 adds nothing.
            const auto term = dims.at(axis) == 1 || strides.at(axis) == 0
                                  ? std::optional<int64_t>(0)
                                  : checkedMultiply(dims.at(axis) - 1, strides.at(axis));
            if(!term.has_value() || __builtin_add_overflow(offset, *term, &offset))
            {
                return std::numeric_limits<int64_t>::max();
            }
        }
        return offset;
    };
    const auto& in = problem.in;
    const auto& out = problem.out;
    const auto& f = problem.filter;
    const int64_t cPerGroup = problem.groups > 0 ? problem.c / problem.groups : problem.c;
    return largest({problem.n, problem.c, in[0], in[1], in[2]}, problem.xStrides) <= MAX
           && largest({problem.k, cPerGroup, f[0], f[1], f[2]}, problem.wStrides) <= MAX
           && largest({problem.n, problem.k, out[0], out[1], out[2]}, problem.yStrides) <= MAX;
}

std::string_view directionName(ConvDirection direction)
{
    switch(direction)
    {
    case ConvDirection::FORWARD:
        return "FWD";
    case ConvDirection::BACKWARD_DATA:
        return "BWD";
    case ConvDirection::BACKWARD_WEIGHTS:
        return "WRW";
    default:
        break;
    }
    return "";
}

std::string_view jitkcDataTypeName(data_objects::DataType dataType)
{
    switch(dataType)
    {
    case data_objects::DataType::FLOAT:
        return "f32";
    case data_objects::DataType::HALF:
        return "f16";
    case data_objects::DataType::BFLOAT16:
        return "bf16";
    default:
        break;
    }
    return "";
}

std::optional<ConvProblem> parseConvProblem(const MatchContext& context,
                                            ConvDirection direction,
                                            std::string* why,
                                            bool acceptEpilogue)
{
    auto fields = convFields(context, direction, acceptEpilogue, why);
    if(!fields.has_value())
    {
        return std::nullopt;
    }
    if(fields->mode != data_objects::ConvMode::CROSS_CORRELATION
       && fields->mode != data_objects::ConvMode::CONVOLUTION)
    {
        return decline<ConvProblem>(why, "conv mode is neither cross-correlation nor convolution");
    }
    const auto& uids = fields->operands;
    if(uids.x == uids.w || uids.x == uids.y || uids.w == uids.y)
    {
        return decline<ConvProblem>(why, "two operands share a tensor");
    }
    const auto x = deviceOperand(context, uids.x, "x", why);
    const auto w = deviceOperand(context, uids.w, "w", why);
    const auto y = deviceOperand(context, uids.y, "y", why);
    if(!x.has_value() || !w.has_value() || !y.has_value())
    {
        return std::nullopt;
    }
    if(x->dataType != w->dataType || x->dataType != y->dataType)
    {
        return decline<ConvProblem>(why, "x, w and y differ in data type");
    }
    if(!convServesComputeType(context.graph.getNodeWrapper(fields->nodeIndex).computeDataType(),
                              x->dataType))
    {
        return decline<ConvProblem>(why, "the compute type is not one a convolution serves");
    }
    const size_t rank = x->dims.size();
    if(w->dims.size() != rank || y->dims.size() != rank)
    {
        return decline<ConvProblem>(why, "x, w and y differ in rank");
    }
    const auto spatialRank = static_cast<int64_t>(rank - 2);
    const Operand* written = &*y;
    if(fields->writtenUid == uids.x)
    {
        written = &*x;
    }
    else if(fields->writtenUid == uids.w)
    {
        written = &*w;
    }
    if(!hasDistinctElements(*written))
    {
        return decline<ConvProblem>(why, "the written tensor has overlapping elements");
    }
    const auto* prePadding = convParameter(fields->prePadding, rank - 2, 0);
    const auto* postPadding = convParameter(fields->postPadding, rank - 2, 0);
    const auto* stride = convParameter(fields->stride, rank - 2, 1);
    const auto* dilation = convParameter(fields->dilation, rank - 2, 1);
    if(prePadding == nullptr || postPadding == nullptr || stride == nullptr || dilation == nullptr)
    {
        return decline<ConvProblem>(why, "malformed padding, stride or dilation");
    }
    const int64_t n = x->dims[0];
    const int64_t c = x->dims[1];
    const int64_t k = w->dims[0];
    const int64_t cPerGroup = w->dims[1];
    if(c % cPerGroup != 0)
    {
        return decline<ConvProblem>(why, "the filter's channels do not divide x's");
    }
    const int64_t groups = c / cPerGroup;
    if(k % groups != 0 || y->dims[0] != n || y->dims[1] != k)
    {
        return decline<ConvProblem>(why, "groups do not divide K, or y's N or K differ");
    }

    ConvProblem problem;
    problem.direction = direction;
    problem.dataType = x->dataType;
    problem.operands = uids;
    problem.spatialRank = spatialRank;
    problem.n = n;
    problem.c = c;
    problem.k = k;
    problem.groups = groups;
    problem.flipFilter = fields->mode == data_objects::ConvMode::CONVOLUTION;
    problem.epilogue = std::move(fields->epilogue);
    const size_t missing = SPATIAL_DIMS - static_cast<size_t>(spatialRank);
    for(size_t a = 0; a < SPATIAL_DIMS; ++a)
    {
        if(a < missing)
        {
            problem.in.at(a) = 1;
            problem.out.at(a) = 1;
            problem.filter.at(a) = 1;
            problem.stride.at(a) = 1;
            problem.dilation.at(a) = 1;
            continue;
        }
        const auto t = static_cast<flatbuffers::uoffset_t>(2 + a - missing);
        const auto p = static_cast<flatbuffers::uoffset_t>(a - missing);
        const auto extent = outputExtent(x->dims[t],
                                         w->dims[t],
                                         (*prePadding)[p],
                                         (*postPadding)[p],
                                         (*stride)[p],
                                         (*dilation)[p]);
        if(!extent.has_value() || *extent != y->dims[t])
        {
            return decline<ConvProblem>(why, "y is not the convolution's output shape");
        }
        problem.in.at(a) = x->dims[t];
        problem.out.at(a) = y->dims[t];
        problem.filter.at(a) = w->dims[t];
        problem.prePadding.at(a) = (*prePadding)[p];
        problem.postPadding.at(a) = (*postPadding)[p];
        problem.stride.at(a) = (*stride)[p];
        problem.dilation.at(a) = (*dilation)[p];
    }
    problem.xStrides = paddedStrides(*x, spatialRank);
    problem.wStrides = paddedStrides(*w, spatialRank);
    problem.yStrides = paddedStrides(*y, spatialRank);

    const auto inElements = product(problem.in);
    const auto outElements = product(problem.out);
    const auto filterElements = product(problem.filter);
    if(!inElements.has_value() || !outElements.has_value() || !filterElements.has_value())
    {
        return decline<ConvProblem>(why, "an extent product overflows 64 bits");
    }
    std::optional<int64_t> written64;
    switch(direction)
    {
    case ConvDirection::FORWARD:
        written64 = checkedProduct({n, k, *outElements});
        break;
    case ConvDirection::BACKWARD_DATA:
        written64 = checkedProduct({n, c, *inElements});
        break;
    case ConvDirection::BACKWARD_WEIGHTS:
        written64 = checkedProduct({k, cPerGroup, *filterElements});
        break;
    default:
        break;
    }
    const auto macs = checkedProduct({n, k, *outElements, cPerGroup, *filterElements});
    if(!written64.has_value() || !macs.has_value())
    {
        return decline<ConvProblem>(why, "the work overflows 64 bits");
    }
    problem.writtenElements = *written64;
    problem.multiplyAccumulates = *macs;
    return problem;
}

void forEachConvArg(const ConvProblem& problem,
                    const std::function<void(const char*, int64_t)>& visit)
{
    const auto& p = problem;
    const auto& set = visit;
    set("N", p.n);
    set("C", p.c);
    set("K", p.k);
    set("G", p.groups);
    set("D", p.in[0]);
    set("H", p.in[1]);
    set("W", p.in[2]);
    set("Z", p.out[0]);
    set("P", p.out[1]);
    set("Q", p.out[2]);
    set("T", p.filter[0]);
    set("R", p.filter[1]);
    set("S", p.filter[2]);
    set("pad_d", p.prePadding[0]);
    set("pad_h", p.prePadding[1]);
    set("pad_w", p.prePadding[2]);
    set("stride_d", p.stride[0]);
    set("stride_h", p.stride[1]);
    set("stride_w", p.stride[2]);
    set("dil_d", p.dilation[0]);
    set("dil_h", p.dilation[1]);
    set("dil_w", p.dilation[2]);
    static constexpr std::array<const char*, TENSOR_DIMS> X_NAMES{
        "x_sn", "x_sc", "x_sd", "x_sh", "x_sw"};
    static constexpr std::array<const char*, TENSOR_DIMS> W_NAMES{
        "w_sk", "w_sc", "w_sd", "w_sh", "w_sw"};
    static constexpr std::array<const char*, TENSOR_DIMS> Y_NAMES{
        "y_sn", "y_sk", "y_sz", "y_sp", "y_sq"};
    for(size_t axis = 0; axis < TENSOR_DIMS; ++axis)
    {
        set(X_NAMES.at(axis), p.xStrides.at(axis));
        set(W_NAMES.at(axis), p.wStrides.at(axis));
        set(Y_NAMES.at(axis), p.yStrides.at(axis));
    }
    set("flip", p.flipFilter ? 1 : 0);
}

void bindConvArgs(const ConvProblem& p, jitkcArgs_t& args)
{
    forEachConvArg(
        p, [&args](const char* name, int64_t value) { jitkcArgsSetInt(&args, name, value); });
}

std::optional<int64_t> convArgValue(const ConvProblem& p, std::string_view name)
{
    std::optional<int64_t> found;
    forEachConvArg(p, [&](const char* argName, int64_t value) {
        if(!found.has_value() && name == argName)
        {
            found = value;
        }
    });
    return found;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
