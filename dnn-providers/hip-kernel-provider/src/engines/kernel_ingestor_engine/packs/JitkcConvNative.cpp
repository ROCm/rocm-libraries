// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include <hip/hip_runtime_api.h>
#include <hipdnn_flatbuffers_sdk/data_objects/convolution_fwd_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/pointwise_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_plugin_sdk/PluginDeviceBuffers.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>
#include <hipdnn_plugin_sdk/RuntimePassByValue.hpp>
#include <hipdnn_plugin_sdk/ingestor/IKernelDispatchHandler.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_plugin_sdk/ingestor/NativeRegistry.hpp>
#include <hipdnn_plugin_sdk/ingestor/SymbolScope.hpp>

#include "core/Handle.hpp"
#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "engines/kernel_ingestor_engine/JitkcKernelCode.hpp"

/**
 * @file JitkcConvNative.cpp
 * @brief Forward convolution, optionally with a fused pointwise tail, served by two jitkc
 *        kernels: conv_fwd_igemm_wmma (implicit GEMM, any groups, 1-D/2-D/3-D) and
 *        conv_fwd_dw_rowtile (depthwise 2-D). A UKD shipped prebuilt runs its object for an
 *        unfused plan on its target; every other plan is compiled at plan build (JIT).
 *
 * Descriptors come from `jitkc hipdnn` over the kernels' .jitkcd.json; every UKD is one knob vector.
 *
 * Until declarative matching (RFC 0018/0020 + the DESIGN §15 fusion slot) lands, this file holds
 * what that would state declaratively:
 *   - the graph pattern: one ConvolutionFwd node, then a chain of pointwise nodes over virtual
 *     intermediates (each node consumes the previous result), the last writing the output;
 *   - the binding: graph tensors and extents -> kernel params (x, w, y, N, C, D, H, W, K, G, Z, P,
 *     Q, T, R, S, pads, strides, dilations);
 *   - the fusion slot: the chain becomes a jitkc fusion request on hook "y". Tensor
 *     operands become pointer params, scalar operands and op attributes become by-value f32
 *     params, so one code object serves every graph of a pattern whatever its values;
 *   - the knob pins: dtype (semantic), and for depthwise the filter / stride buckets.
 * Per-variant applicability (tile constraints, channel divisibility, size limits, output-extent
 * facts) is the jitkc descriptor's, evaluated without compiling (checkJitkcMatch).
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{

using namespace hipdnn_plugin_sdk::ingestor;
namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;
using data_objects::DataType;
using data_objects::PointwiseMode;

namespace
{

enum class ConvKernel
{
    IGEMM,
    DEPTHWISE
};

const char* engineLabel(ConvKernel k)
{
    return k == ConvKernel::IGEMM ? "jitkc:conv_fwd_igemm_wmma" : "jitkc:conv_fwd_dw_rowtile";
}

constexpr std::string_view X_TOKEN = "jitkc_conv.x.uid";
constexpr std::string_view W_TOKEN = "jitkc_conv.w.uid";
constexpr std::string_view Y_TOKEN = "jitkc_conv.y.uid";
constexpr std::string_view OPS_TOKEN = "jitkc_conv.fused_ops";

/// Pointwise nodes a fused graph may chain after its convolution.
constexpr size_t MAX_CHAIN = 8;
/// Tensor and value operands one chain may read.
constexpr size_t MAX_OPERANDS = 4;
constexpr size_t MAX_SCALARS = 12;

/// A tensor the chain reads: per channel ([1, K, 1...]), per element (the output's dims, any
/// strides), or one element ([1, 1, ...]).
struct EpOperand
{
    enum class Form
    {
        PER_CHANNEL,
        PER_ELEMENT,
        ELEMENT0
    } form
        = Form::PER_CHANNEL;
    int64_t uid = 0;
    DataType dataType = DataType::UNSET;
    int64_t channelStride = 1; ///< PER_CHANNEL
    std::vector<int64_t> strides; ///< PER_ELEMENT: n, k, spatial...
};

/// A by-value f32 the chain reads: a node attribute (fixed at plan build) or a scalar tensor
/// (constant, or supplied at execute).
struct EpScalar
{
    float value = 0.0F;
    std::optional<hipdnn_plugin_sdk::ScalarOperand> runtime;
};

/// One op of the chain in fusion-request terms.
struct EpStep
{
    std::string op;
    int operand = -1; ///< tensor rhs
    int scalar = -1; ///< value rhs
    bool reverse = false; ///< rhs op v
    std::vector<std::pair<std::string, int>> attrs; ///< attribute -> scalar slot
};

struct ConvProblem
{
    DataType dataType = DataType::UNSET;
    int spatialRank = 2;
    int64_t n = 0, c = 0, k = 0, g = 1;
    std::array<int64_t, 3> in = {1, 1, 1}; ///< D H W
    std::array<int64_t, 3> out = {1, 1, 1}; ///< Z P Q
    std::array<int64_t, 3> filter = {1, 1, 1}; ///< T R S
    std::array<int64_t, 3> pad = {0, 0, 0};
    std::array<int64_t, 3> stride = {1, 1, 1};
    std::array<int64_t, 3> dilation = {1, 1, 1};
    int64_t xUid = 0, wUid = 0, yUid = 0;
    std::vector<EpStep> steps;
    std::vector<EpOperand> operands;
    std::vector<EpScalar> scalars;
    std::string opsText; ///< for logs: "add>relu"
};

void decline(ConvKernel kernel, const std::string& why)
{
    HIPDNN_PLUGIN_LOG_INFO(engineLabel(kernel) << " declined the graph: " << why);
}

const data_objects::TensorAttributes* tensorOf(const MatchContext& context, int64_t uid)
{
    const auto& tensors = context.graph.getTensorMap();
    const auto it = tensors.find(uid);
    return it == tensors.end() ? nullptr : it->second;
}

bool isFloatType(DataType t)
{
    return t == DataType::FLOAT || t == DataType::HALF || t == DataType::BFLOAT16;
}

int64_t elementBytes(DataType t)
{
    return t == DataType::FLOAT ? 4 : 2;
}

const char* jitkcTypeName(DataType t)
{
    if(t == DataType::FLOAT)
    {
        return "f32";
    }
    return t == DataType::HALF ? "f16" : "bf16";
}

bool ragged(const data_objects::TensorAttributes& t)
{
    return t.ragged_offset_tensor_uid().has_value() || t.ragged_offset_multiplier() != 1;
}

std::vector<int64_t> dimsOf(const data_objects::TensorAttributes& t)
{
    return t.dims() != nullptr ? std::vector<int64_t>(t.dims()->begin(), t.dims()->end())
                               : std::vector<int64_t>{};
}

std::vector<int64_t> stridesOf(const data_objects::TensorAttributes& t)
{
    return t.strides() != nullptr ? std::vector<int64_t>(t.strides()->begin(), t.strides()->end())
                                  : std::vector<int64_t>{};
}

/// Device data the kernel addresses with 16-byte vector accesses.
bool isConvOperand(const data_objects::TensorAttributes* t)
{
    return t != nullptr && !t->virtual_()
           && !hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(t)
           && !t->is_runtime_pass_by_value() && !ragged(*t) && t->alignment() >= 16
           && t->alignment() % 16 == 0 && t->dims() != nullptr && t->strides() != nullptr
           && t->dims()->size() == t->strides()->size();
}

/// [N, C, spatial...] dims stored packed channels-last (N spatial... C). A unit-extent axis
/// never contributes to an address, so its stride is not checked.
bool packedChannelsLast(const std::vector<int64_t>& dims, const std::vector<int64_t>& strides)
{
    if(dims.size() < 3 || strides.size() != dims.size())
    {
        return false;
    }
    std::vector<size_t> order{1};
    for(size_t a = dims.size() - 1; a >= 2; --a)
    {
        order.push_back(a);
    }
    order.push_back(0);
    int64_t expected = 1;
    for(const size_t a : order)
    {
        if(dims[a] < 1)
        {
            return false;
        }
        if(dims[a] != 1 && strides[a] != expected)
        {
            return false;
        }
        expected *= dims[a];
    }
    return true;
}

std::optional<std::vector<int64_t>>
    convParameter(const flatbuffers::Vector<int64_t>* v, size_t size, int64_t minimum)
{
    if(v == nullptr || v->size() != size)
    {
        return std::nullopt;
    }
    std::vector<int64_t> r(v->begin(), v->end());
    for(const auto x : r)
    {
        if(x < minimum || x > std::numeric_limits<int32_t>::max())
        {
            return std::nullopt;
        }
    }
    return r;
}

template <typename Optional>
bool nanValue(const Optional& v)
{
    return v.has_value() && std::isnan(*v);
}

/// The compute type a pointwise node asks for is one the f32 chain honours (cuDNN-style bias
/// nodes may ask for the 16-bit type of their operand or output: f32 is at least that precise).
bool computeTypeServed(DataType compute, DataType operandType, DataType outputType)
{
    switch(compute)
    {
    case DataType::UNSET:
    case DataType::FLOAT:
        return true;
    case DataType::HALF:
    case DataType::BFLOAT16:
        return compute == operandType || compute == outputType;
    default:
        return false;
    }
}

class ChainParser
{
public:
    ChainParser(const MatchContext& context,
                ConvKernel kernel,
                ConvProblem& problem,
                std::vector<int64_t> yDims)
        : _context(context)
        , _kernel(kernel)
        , _problem(problem)
        , _dims(std::move(yDims))
    {
    }

    int addScalarValue(float v)
    {
        EpScalar s;
        s.value = v;
        _problem.scalars.push_back(s);
        return static_cast<int>(_problem.scalars.size() - 1);
    }

    /// The non-chain input of a binary node as a tensor operand or a value; empty on success.
    std::string addBinaryInput(int64_t uid, EpStep& step, DataType& inputType)
    {
        const auto* t = tensorOf(_context, uid);
        if(t == nullptr || t->virtual_() || ragged(*t) || t->dims() == nullptr)
        {
            return "a binary operand is virtual, ragged or missing (only conv-chain results may be "
                   "virtual)";
        }
        inputType = t->data_type();
        const auto dims = dimsOf(*t);
        if(hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(t))
        {
            if(!std::all_of(dims.begin(), dims.end(), [](int64_t e) { return e == 1; }))
            {
                return "a host scalar operand has more than one element";
            }
            if(!isFloatType(t->data_type()) && t->data_type() != DataType::DOUBLE)
            {
                return "a host scalar operand is not floating point";
            }
            EpScalar s;
            try
            {
                const auto op = hipdnn_plugin_sdk::makeScalarOperand(
                    _context.graph.getTensorMap(), uid, "conv epilogue scalar");
                if(op.isRuntimeUserSupplied)
                {
                    s.runtime = op;
                }
                else
                {
                    s.value = static_cast<float>(hipdnn_plugin_sdk::toDouble(op.bakedDefault));
                }
            }
            catch(const hipdnn_plugin_sdk::HipdnnPluginException& e)
            {
                return std::string("host scalar operand: ") + e.what();
            }
            _problem.scalars.push_back(s);
            step.scalar = static_cast<int>(_problem.scalars.size() - 1);
            return {};
        }
        if(t->is_runtime_pass_by_value())
        {
            return "a runtime pass-by-value operand that is not a host scalar";
        }
        if(dims.size() != _dims.size())
        {
            return "a tensor operand's rank differs from the output's";
        }
        if(!isFloatType(t->data_type()) || t->alignment() < elementBytes(t->data_type()))
        {
            return "a tensor operand is not f32/f16/bf16 or is under-aligned";
        }
        const auto strides = stridesOf(*t);
        if(strides.size() != dims.size()
           || std::any_of(strides.begin(), strides.end(), [](int64_t s) { return s < 0; }))
        {
            return "a tensor operand has malformed strides";
        }
        EpOperand operand;
        operand.uid = uid;
        operand.dataType = t->data_type();
        bool allOnes = true;
        bool perChannel = true;
        bool full = true;
        for(size_t a = 0; a < dims.size(); ++a)
        {
            allOnes &= dims[a] == 1;
            perChannel &= a == 1 ? dims[a] == _dims[1] : dims[a] == 1;
            full &= dims[a] == _dims[a];
        }
        int64_t maxOffset = 0;
        for(size_t a = 0; a < dims.size(); ++a)
        {
            maxOffset += (dims[a] - 1) * strides[a];
        }
        if(maxOffset > std::numeric_limits<int32_t>::max())
        {
            return "a tensor operand spans more than 2^31 elements (32-bit operand offsets)";
        }
        if(allOnes)
        {
            operand.form = EpOperand::Form::ELEMENT0;
        }
        else if(perChannel)
        {
            operand.form = EpOperand::Form::PER_CHANNEL;
            operand.channelStride = strides[1];
        }
        else if(full)
        {
            operand.form = EpOperand::Form::PER_ELEMENT;
            operand.strides = strides;
            // The igemm hook passes the flattened output pixel m: a per-element operand must be
            // laid out as y is (packed channels-last), offset m * K + k.
            if(_kernel == ConvKernel::IGEMM && !packedChannelsLast(dims, strides))
            {
                return "a per-element operand is not packed channels-last (the igemm hook indexes "
                       "it by "
                       "the flattened output pixel)";
            }
        }
        else
        {
            return "a tensor operand broadcasts over an axis pattern other than per-channel / "
                   "scalar / full";
        }
        _problem.operands.push_back(operand);
        step.operand = static_cast<int>(_problem.operands.size() - 1);
        return {};
    }

    /// Empty on success; the chain's last output uid in @p outputUid.
    std::string parse(int64_t convOutputUid, int64_t& outputUid)
    {
        const auto& graph = _context.graph;
        const uint32_t nodes = graph.nodeCount();
        outputUid = convOutputUid;
        if(nodes <= 1)
        {
            return {};
        }
        if(nodes - 1 > MAX_CHAIN)
        {
            return "more than " + std::to_string(MAX_CHAIN) + " pointwise nodes";
        }
        std::vector<bool> used(nodes, false);
        for(uint32_t i = 0; i < nodes; ++i)
        {
            used[i] = graph.getNodeWrapper(i).attributesType()
                      == data_objects::NodeAttributes::ConvolutionFwdAttributes;
        }
        int64_t current = convOutputUid;
        std::vector<int64_t> chain{current};
        for(uint32_t step = 1; step < nodes; ++step)
        {
            const auto* in = tensorOf(_context, current);
            if(in == nullptr || !in->virtual_() || ragged(*in) || !isFloatType(in->data_type())
               || dimsOf(*in) != _dims)
            {
                return "an intermediate is not a virtual float tensor of the conv output's dims";
            }
            // The node consuming the running value.
            const data_objects::PointwiseAttributes* pw = nullptr;
            uint32_t at = 0;
            for(uint32_t i = 0; i < nodes; ++i)
            {
                if(used[i])
                {
                    continue;
                }
                const auto& node = graph.getNodeWrapper(i);
                if(node.attributesType() != data_objects::NodeAttributes::PointwiseAttributes)
                {
                    return "a node other than ConvolutionFwd and Pointwise";
                }
                const auto& cand = node.attributesAs<data_objects::PointwiseAttributes>();
                if(cand.in_0_tensor_uid() == current
                   || (cand.in_1_tensor_uid().has_value() && *cand.in_1_tensor_uid() == current))
                {
                    if(pw != nullptr)
                    {
                        return "the running value feeds two nodes (not a chain)";
                    }
                    pw = &cand;
                    at = i;
                }
            }
            if(pw == nullptr)
            {
                return "a pointwise node does not consume the previous result (not a chain)";
            }
            used[at] = true;
            if(pw->in_2_tensor_uid().has_value() || pw->axis_tensor_uid().has_value())
            {
                return "a pointwise node with in_2 or axis";
            }
            const auto mode = pw->operation();
            if(mode != PointwiseMode::RELU_FWD
               && (pw->relu_lower_clip().has_value() || pw->relu_upper_clip().has_value()
                   || pw->relu_lower_clip_slope().has_value()))
            {
                return "relu attributes on a non-relu node";
            }
            if((mode != PointwiseMode::SWISH_FWD && pw->swish_beta().has_value())
               || (mode != PointwiseMode::ELU_FWD && pw->elu_alpha().has_value())
               || (mode != PointwiseMode::SOFTPLUS_FWD && pw->softplus_beta().has_value()))
            {
                return "an activation attribute on a node of another mode";
            }
            if(nanValue(pw->relu_lower_clip()) || nanValue(pw->relu_upper_clip())
               || nanValue(pw->relu_lower_clip_slope()) || nanValue(pw->swish_beta())
               || nanValue(pw->elu_alpha()) || nanValue(pw->softplus_beta()))
            {
                return "a NaN activation attribute";
            }

            EpStep s;
            DataType operandType = DataType::UNSET;
            const char* binary = nullptr;
            switch(mode)
            {
            case PointwiseMode::ADD:
                binary = "add";
                break;
            case PointwiseMode::SUB:
                binary = "sub";
                break;
            case PointwiseMode::MUL:
                binary = "mul";
                break;
            case PointwiseMode::DIV:
                binary = "div";
                break;
            case PointwiseMode::MIN_OP:
                binary = "min";
                break;
            case PointwiseMode::MAX_OP:
                binary = "max";
                break;
            default:
                break;
            }
            if(binary != nullptr)
            {
                if(!pw->in_1_tensor_uid().has_value())
                {
                    return std::string("binary ") + binary + " without in_1";
                }
                const int64_t in0 = pw->in_0_tensor_uid();
                const int64_t in1 = *pw->in_1_tensor_uid();
                if(in0 == current && in1 == current)
                {
                    return "a binary node reading the running value twice";
                }
                s.op = binary;
                s.reverse = in1 == current; // other op v
                if(auto e = addBinaryInput(in0 == current ? in1 : in0, s, operandType); !e.empty())
                {
                    return e;
                }
            }
            else
            {
                if(pw->in_0_tensor_uid() != current || pw->in_1_tensor_uid().has_value())
                {
                    return "a unary node with a second input";
                }
                switch(mode)
                {
                case PointwiseMode::RELU_FWD:
                {
                    s.op = "relu";
                    const float lo = pw->relu_lower_clip().value_or(0.0F);
                    const float slope = pw->relu_lower_clip_slope().value_or(0.0F);
                    // Plain relu keeps the one-max form; clipped / leaky relu reads its values as params.
                    if(lo != 0.0F || slope != 0.0F)
                    {
                        s.attrs.emplace_back("lo", addScalarValue(lo));
                        s.attrs.emplace_back("slope", addScalarValue(slope));
                    }
                    if(pw->relu_upper_clip().has_value())
                    {
                        s.attrs.emplace_back("hi", addScalarValue(*pw->relu_upper_clip()));
                    }
                    break;
                }
                case PointwiseMode::SWISH_FWD:
                    s.op = "swish";
                    s.attrs.emplace_back("beta", addScalarValue(pw->swish_beta().value_or(1.0F)));
                    break;
                case PointwiseMode::ELU_FWD:
                    s.op = "elu";
                    s.attrs.emplace_back("alpha", addScalarValue(pw->elu_alpha().value_or(1.0F)));
                    break;
                case PointwiseMode::SOFTPLUS_FWD:
                {
                    const float beta = pw->softplus_beta().value_or(1.0F);
                    if(!(beta > 0.0F) || std::isinf(beta))
                    {
                        return "softplus beta not finite positive";
                    }
                    s.op = "softplus";
                    s.attrs.emplace_back("beta", addScalarValue(beta));
                    break;
                }
                case PointwiseMode::GELU_FWD:
                    s.op = "gelu_erf";
                    break;
                case PointwiseMode::GELU_APPROX_TANH_FWD:
                    s.op = "gelu_tanh";
                    break;
                case PointwiseMode::SIGMOID_FWD:
                    s.op = "sigmoid";
                    break;
                case PointwiseMode::TANH_FWD:
                    s.op = "tanh";
                    break;
                case PointwiseMode::ABS:
                    s.op = "abs";
                    break;
                case PointwiseMode::NEG:
                    s.op = "neg";
                    break;
                case PointwiseMode::EXP:
                    s.op = "exp";
                    break;
                case PointwiseMode::LOG:
                    s.op = "log";
                    break;
                case PointwiseMode::SQRT:
                    s.op = "sqrt";
                    break;
                case PointwiseMode::RSQRT:
                    s.op = "rsqrt";
                    break;
                case PointwiseMode::RECIPROCAL:
                    s.op = "recip";
                    break;
                case PointwiseMode::ERF:
                    s.op = "erf";
                    break;
                case PointwiseMode::IDENTITY:
                    s.op = "identity";
                    break;
                default:
                    return std::string("pointwise mode ")
                           + data_objects::EnumNamePointwiseMode(mode)
                           + " is not in the fusion vocabulary";
                }
            }
            if(_problem.operands.size() > MAX_OPERANDS || _problem.scalars.size() > MAX_SCALARS)
            {
                return "too many fused operands";
            }
            const int64_t outUid = pw->out_0_tensor_uid();
            if(std::find(chain.begin(), chain.end(), outUid) != chain.end())
            {
                return "a pointwise node writes a tensor of the chain twice";
            }
            const auto* outTensor = tensorOf(_context, outUid);
            if(outTensor == nullptr)
            {
                return "a pointwise output is missing";
            }
            if(!computeTypeServed(
                   graph.getNodeWrapper(at).computeDataType(), operandType, outTensor->data_type()))
            {
                return "a pointwise node's compute type is not f32 (or its operand's / output's "
                       "16-bit type)";
            }
            _problem.opsText += (_problem.opsText.empty() ? "" : ">") + s.op;
            _problem.steps.push_back(std::move(s));
            chain.push_back(outUid);
            current = outUid;
        }
        outputUid = current;
        return {};
    }

private:
    const MatchContext& _context;
    ConvKernel _kernel;
    ConvProblem& _problem;
    std::vector<int64_t> _dims;
};

/// The graph as @p kernel runs it, or nullopt (logged) when it declines.
std::optional<ConvProblem> parseProblem(const MatchContext& context, ConvKernel kernel, bool log)
{
    const auto no = [&](const std::string& why) -> std::optional<ConvProblem> {
        if(log)
        {
            decline(kernel, why);
        }
        return std::nullopt;
    };
    const auto& graph = context.graph;
    if(graph.nodeCount() < 1 || graph.getGraph().is_override_shape_enabled())
    {
        return no("empty graph or override shapes");
    }
    const data_objects::ConvolutionFwdAttributes* conv = nullptr;
    for(uint32_t i = 0; i < graph.nodeCount(); ++i)
    {
        const auto& node = graph.getNodeWrapper(i);
        if(node.attributesType() == data_objects::NodeAttributes::ConvolutionFwdAttributes)
        {
            if(conv != nullptr)
            {
                return no("two convolution nodes");
            }
            conv = &node.attributesAs<data_objects::ConvolutionFwdAttributes>();
            const auto compute = node.computeDataType();
            if(compute != DataType::UNSET && compute != DataType::FLOAT)
            {
                return no("conv compute type is not f32 (the kernels accumulate in f32)");
            }
        }
    }
    if(conv == nullptr)
    {
        return no("no ConvolutionFwd node");
    }
    if(conv->conv_mode() != data_objects::ConvMode::CROSS_CORRELATION)
    {
        return no("conv_mode CONVOLUTION (flipped filter) is not served");
    }
    ConvProblem p;
    const auto* convY = tensorOf(context, conv->y_tensor_uid());
    if(convY == nullptr || convY->dims() == nullptr)
    {
        return no("conv y missing");
    }
    const auto yDims = dimsOf(*convY);
    if(graph.nodeCount() > 1)
    {
        ChainParser chain(context, kernel, p, yDims);
        int64_t out = 0;
        if(const auto e = chain.parse(conv->y_tensor_uid(), out); !e.empty())
        {
            return no("fusion: " + e);
        }
        p.yUid = out;
    }
    else
    {
        p.yUid = conv->y_tensor_uid();
    }
    p.xUid = conv->x_tensor_uid();
    p.wUid = conv->w_tensor_uid();
    if(p.xUid == p.wUid || p.xUid == p.yUid || p.wUid == p.yUid)
    {
        return no("aliased operands");
    }
    const auto* x = tensorOf(context, p.xUid);
    const auto* w = tensorOf(context, p.wUid);
    const auto* y = tensorOf(context, p.yUid);
    if(!isConvOperand(x) || !isConvOperand(w) || !isConvOperand(y))
    {
        return no(
            "x/w/y must be 16-byte-aligned device tensors (not virtual, host scalar or ragged)");
    }
    const DataType dt = x->data_type();
    if(w->data_type() != dt || y->data_type() != dt)
    {
        return no("x, w and y differ in data type");
    }
    if(kernel == ConvKernel::IGEMM ? (dt != DataType::HALF && dt != DataType::BFLOAT16)
                                   : !isFloatType(dt))
    {
        return no(std::string("data type ") + data_objects::EnumNameDataType(dt)
                  + " is not served");
    }
    p.dataType = dt;
    const auto xd = dimsOf(*x);
    const auto wd = dimsOf(*w);
    const auto yd = dimsOf(*y);
    const size_t rank = xd.size();
    if(rank < 3 || rank > 5 || wd.size() != rank || yd.size() != rank || yd != yDims)
    {
        return no("ranks differ or are outside 3..5, or the written output's dims differ from the "
                  "conv's");
    }
    if(kernel == ConvKernel::DEPTHWISE && rank != 4)
    {
        return no("depthwise serves 2-D only");
    }
    if(!packedChannelsLast(xd, stridesOf(*x)) || !packedChannelsLast(wd, stridesOf(*w))
       || !packedChannelsLast(yd, stridesOf(*y)))
    {
        return no("x/w/y are not packed channels-last (NHWC / KRSC); NCHW is not served");
    }
    const size_t sr = rank - 2;
    const auto pre = convParameter(conv->pre_padding(), sr, 0);
    const auto post = convParameter(conv->post_padding(), sr, 0);
    const auto str = convParameter(conv->stride(), sr, 1);
    const auto dil = convParameter(conv->dilation(), sr, 1);
    if(!pre || !post || !str || !dil)
    {
        return no("malformed padding / stride / dilation");
    }
    if(*pre != *post)
    {
        return no("asymmetric padding (the kernels take one pad per axis)");
    }
    p.spatialRank = static_cast<int>(sr);
    p.n = xd[0];
    p.c = xd[1];
    p.k = wd[0];
    if(wd[1] < 1 || p.c % wd[1] != 0)
    {
        return no("filter channels do not divide input channels");
    }
    p.g = p.c / wd[1];
    if(p.k % p.g != 0 || yd[0] != p.n || yd[1] != p.k)
    {
        return no("groups do not divide K, or y's N / K differ");
    }
    const int missing = 3 - p.spatialRank;
    for(int a = 0; a < p.spatialRank; ++a)
    {
        const auto s = static_cast<size_t>(missing) + static_cast<size_t>(a);
        const auto ta = static_cast<size_t>(a) + 2;
        p.in[s] = xd[ta];
        p.out[s] = yd[ta];
        p.filter[s] = wd[ta];
        p.pad[s] = (*pre)[static_cast<size_t>(a)];
        p.stride[s] = (*str)[static_cast<size_t>(a)];
        p.dilation[s] = (*dil)[static_cast<size_t>(a)];
        const int64_t span = p.in[s] + 2 * p.pad[s] - p.dilation[s] * (p.filter[s] - 1) - 1;
        if(span < 0 || span / p.stride[s] + 1 != p.out[s])
        {
            return no("y's spatial dims are not the convolution's output extents");
        }
    }
    for(const int64_t v : {p.n, p.c, p.k, p.in[0], p.in[1], p.in[2], p.out[0], p.out[1], p.out[2]})
    {
        if(v > std::numeric_limits<int32_t>::max())
        {
            return no("an extent exceeds 32 bits");
        }
    }
    if(kernel == ConvKernel::DEPTHWISE && (p.g != p.c || p.k != p.c))
    {
        return no("not depthwise (groups == C == K)");
    }
    return p;
}

JitkcArgs problemArgs(const ConvProblem& p, ConvKernel kernel)
{
    auto args = makeJitkcArgs();
    const auto set = [&](const char* name, int64_t v) { jitkcArgsSetInt(args.get(), name, v); };
    set("N", p.n);
    set("C", p.c);
    set("H", p.in[1]);
    set("W", p.in[2]);
    set("K", p.k);
    set("P", p.out[1]);
    set("Q", p.out[2]);
    set("pad_h", p.pad[1]);
    set("pad_w", p.pad[2]);
    set("stride_h", p.stride[1]);
    set("stride_w", p.stride[2]);
    set("dil_h", p.dilation[1]);
    set("dil_w", p.dilation[2]);
    if(kernel == ConvKernel::IGEMM)
    {
        set("D", p.in[0]);
        set("G", p.g);
        set("Z", p.out[0]);
        set("T", p.filter[0]);
        set("R", p.filter[1]);
        set("S", p.filter[2]);
        set("pad_d", p.pad[0]);
        set("stride_d", p.stride[0]);
        set("dil_d", p.dilation[0]);
    }
    return args;
}

/// The jitkc fusion request for the chain, or empty when unfused. Operands are params
/// t<i> (pointers), s<i> (f32 values) and, for per-element operands on the depthwise kernel,
/// t<i>_sn / _sp / _sq / _sk (i32 strides): no shape or value is baked into the code.
std::string fusionRequest(const ConvProblem& p, ConvKernel kernel)
{
    if(p.steps.empty())
    {
        return {};
    }
    std::ostringstream params;
    std::ostringstream ops;
    bool first = true;
    const auto addParam = [&](const std::string& name, const std::string& type) {
        params << (first ? "" : ",") << R"({"name":")" << name << R"(","type":")" << type
               << R"("})";
        first = false;
    };
    for(size_t i = 0; i < p.operands.size(); ++i)
    {
        const auto& o = p.operands[i];
        const std::string t = "t" + std::to_string(i);
        addParam(t, std::string("ptr<") + jitkcTypeName(o.dataType) + ",global>");
        if(o.form == EpOperand::Form::PER_ELEMENT && kernel == ConvKernel::DEPTHWISE)
        {
            for(const char* s : {"_sn", "_sp", "_sq", "_sk"})
            {
                addParam(t + s, "i32");
            }
        }
    }
    for(size_t i = 0; i < p.scalars.size(); ++i)
    {
        addParam("s" + std::to_string(i), "f32");
    }
    for(size_t si = 0; si < p.steps.size(); ++si)
    {
        const auto& s = p.steps[si];
        ops << (si != 0 ? "," : "") << R"({"op":")" << s.op << '"';
        if(s.operand >= 0)
        {
            const auto& o = p.operands[static_cast<size_t>(s.operand)];
            const std::string t = "t" + std::to_string(s.operand);
            ops << R"(,"rhs":{"param":")" << t << '"';
            switch(o.form)
            {
            case EpOperand::Form::ELEMENT0:
                ops << R"(,"index":[])";
                break;
            case EpOperand::Form::PER_CHANNEL:
                ops << R"(,"index":["k"],"strides":[)" << o.channelStride << "]";
                break;
            case EpOperand::Form::PER_ELEMENT:
                if(kernel == ConvKernel::IGEMM)
                {
                    ops << R"(,"index":["m","k"],"strides":["K",1])";
                }
                else
                {
                    ops << R"(,"index":["n","p","q","k"],"strides":[")" << t << R"(_sn",")" << t
                        << R"(_sp",")" << t << R"(_sq",")" << t << R"(_sk"])";
                }
                break;
            default:
                break;
            }
            ops << "}";
        }
        else if(s.scalar >= 0)
        {
            ops << R"(,"rhs":{"param":"s)" << s.scalar << R"("})";
        }
        if(s.reverse)
        {
            ops << R"(,"reverse":true)";
        }
        for(const auto& [name, slot] : s.attrs)
        {
            ops << R"(,")" << name << R"(":{"param":"s)" << slot << R"("})";
        }
        ops << "}";
    }
    return R"({"schema":"jitkc.fusion/v0","params":[)" + params.str() + R"(],"hooks":{"y":[)"
           + ops.str() + "]}}";
}

std::optional<BoundTokens> graphMatchesFor(const MatchContext& context, ConvKernel kernel)
{
    const auto p = parseProblem(context, kernel, true);
    if(!p)
    {
        return std::nullopt;
    }
    BoundTokens bound;
    bound[std::string(X_TOKEN)] = p->xUid;
    bound[std::string(W_TOKEN)] = p->wUid;
    bound[std::string(Y_TOKEN)] = p->yUid;
    bound[std::string(OPS_TOKEN)] = static_cast<int64_t>(p->steps.size());
    return bound;
}

std::optional<BoundTokens> graphMatchesIgemm(const MatchContext& context)
{
    return graphMatchesFor(context, ConvKernel::IGEMM);
}

std::optional<BoundTokens> graphMatchesDw(const MatchContext& context)
{
    return graphMatchesFor(context, ConvKernel::DEPTHWISE);
}

bool kernelMatchesFor(const MatchContext& context, const KernelDefinition& kernel, ConvKernel which)
{
    const auto p = parseProblem(context, which, false);
    if(!p || kernel.getStringMetadata("dtype") != jitkcTypeName(p->dataType))
    {
        return false;
    }
    if(which == ConvKernel::DEPTHWISE
       && (kernel.getIntMetadata("R") != p->filter[1]
           || kernel.getIntMetadata("S") != p->filter[2]))
    {
        return false;
    }
    const auto args = problemArgs(*p, which);
    return checkJitkcMatch(context, kernel, *args, /*requiresJit=*/!p->steps.empty()).empty();
}

bool kernelMatchesIgemm(const MatchContext& context,
                        const BoundTokens& /*bound*/,
                        const KernelDefinition& kernel)
{
    return kernelMatchesFor(context, kernel, ConvKernel::IGEMM);
}

bool kernelMatchesDw(const MatchContext& context,
                     const BoundTokens& /*bound*/,
                     const KernelDefinition& kernel)
{
    return kernelMatchesFor(context, kernel, ConvKernel::DEPTHWISE);
}

/// igemm: tile utilisation (M x K/G covered by the block tiles) times device fill (two blocks
/// per CU), then the tuned features the kernel report found fastest (vec 8, LDS-staged epilogue,
/// swizzled tiles, bk 32), then the larger tile.
double scoreIgemm(const MatchContext& context,
                  const BoundTokens& /*bound*/,
                  const KernelDefinition& kernel)
{
    const auto p = parseProblem(context, ConvKernel::IGEMM, false);
    if(!p)
    {
        return -1.0;
    }
    const auto m = static_cast<double>(p->n * p->out[0] * p->out[1] * p->out[2]);
    const int64_t kPerGroup = p->k / p->g; // exact: parseProblem requires g | k
    const auto kg = static_cast<double>(kPerGroup);
    const auto bm = static_cast<double>(kernel.getIntMetadata("bm"));
    const auto bn = static_cast<double>(kernel.getIntMetadata("bn"));
    const double tiles = std::ceil(m / bm) * std::ceil(kg / bn) * static_cast<double>(p->g);
    const double util = (m * kg * static_cast<double>(p->g)) / (tiles * bm * bn);
    const double cus = std::max(1, context.deviceProperties.multiProcessorCount);
    const double fill = std::min(1.0, tiles / (2.0 * cus));
    double s = 1000.0 * util * fill;
    s += kernel.getIntMetadata("vec") == 8 ? 20.0 : 0.0;
    s += kernel.getIntMetadata("epi") == 1 ? 10.0 : 0.0;
    s += kernel.getIntMetadata("swz") == 1 ? 5.0 : 0.0;
    s += kernel.getIntMetadata("bk") == 32 ? 3.0 : 0.0;
    s += kernel.getIntMetadata("wpe") == 4 ? 2.0 : 0.0;
    s += std::log2(bm * bn) * 0.1;
    return s;
}

/// Depthwise: output-tile utilisation, then two channels per lane, then the larger tile.
double scoreDw(const MatchContext& context,
               const BoundTokens& /*bound*/,
               const KernelDefinition& kernel)
{
    const auto p = parseProblem(context, ConvKernel::DEPTHWISE, false);
    if(!p)
    {
        return -1.0;
    }
    const auto pp = static_cast<double>(p->out[1]);
    const auto qq = static_cast<double>(p->out[2]);
    const auto th = static_cast<double>(kernel.getIntMetadata("th"));
    const auto tw = static_cast<double>(kernel.getIntMetadata("tw"));
    const double util = (pp * qq) / (std::ceil(pp / th) * th * std::ceil(qq / tw) * tw);
    return 1000.0 * util + (kernel.getIntMetadata("vec") == 2 ? 20.0 : 0.0) + th * tw * 0.1;
}

class PreparedJitkcConv : public PreparedDispatch
{
public:
    PreparedJitkcConv(JitkcLoadedKernel jitKernel, ConvProblem p, ConvKernel k)
        : jit(std::move(jitKernel))
        , problem(std::move(p))
        , kernel(k)
    {
    }

    JitkcLoadedKernel jit;
    ConvProblem problem;
    ConvKernel kernel;
};

class DispatchHandler : public IKernelDispatchHandler<Handle>
{
public:
    explicit DispatchHandler(ConvKernel kernel)
        : _kernel(kernel)
    {
    }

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
        auto p = parseProblem(context, _kernel, false);
        if(!p)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                std::string(engineLabel(_kernel)) + ": graph no longer matches at prepare");
        }
        // This UKD's knob vector plus the chain, for the plan's device: prebuilt when unfused
        // and shipped for it, otherwise JIT.
        const std::string fusion = fusionRequest(*p, _kernel);
        auto compiled = loadJitkcKernel(context, kernel, fusion.empty() ? nullptr : fusion.c_str());
        const auto args = problemArgs(*p, _kernel);
        applyJitkcLaunchDims(compiled.code, *compiled.artifact, *args);
        return std::make_unique<PreparedJitkcConv>(std::move(compiled), std::move(*p), _kernel);
    }

    void launch(const Handle& handle,
                const PreparedDispatch& prepared,
                const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                uint32_t numDeviceBuffers,
                void* /*workspace*/) const override
    {
        const auto& pd = dynamic_cast<const PreparedJitkcConv&>(prepared);
        const auto& p = pd.problem;
        const auto args = problemArgs(p, pd.kernel);
        const auto ptr = [&](int64_t uid) {
            return hipdnn_plugin_sdk::findDeviceBuffer(uid, deviceBuffers, numDeviceBuffers).ptr;
        };
        jitkcArgsSetPtr(args.get(), "x", ptr(p.xUid));
        jitkcArgsSetPtr(args.get(), "w", ptr(p.wUid));
        jitkcArgsSetPtr(args.get(), "y", ptr(p.yUid));
        for(size_t i = 0; i < p.operands.size(); ++i)
        {
            const auto& o = p.operands[i];
            const std::string t = "t" + std::to_string(i);
            jitkcArgsSetPtr(args.get(), t.c_str(), ptr(o.uid));
            if(o.form == EpOperand::Form::PER_ELEMENT && pd.kernel == ConvKernel::DEPTHWISE)
            {
                // [N, K, H, W] strides -> the hook's (n, p, q, k).
                jitkcArgsSetInt(args.get(), (t + "_sn").c_str(), o.strides[0]);
                jitkcArgsSetInt(args.get(), (t + "_sp").c_str(), o.strides[2]);
                jitkcArgsSetInt(args.get(), (t + "_sq").c_str(), o.strides[3]);
                jitkcArgsSetInt(args.get(), (t + "_sk").c_str(), o.strides[1]);
            }
        }
        for(size_t i = 0; i < p.scalars.size(); ++i)
        {
            const auto& s = p.scalars[i];
            const double v
                = s.runtime ? hipdnn_plugin_sdk::toDouble(hipdnn_plugin_sdk::resolveScalarOperand(
                                  *s.runtime, deviceBuffers, numDeviceBuffers))
                            : static_cast<double>(s.value);
            jitkcArgsSetFloat(args.get(), ("s" + std::to_string(i)).c_str(), v);
        }
        launchJitkc(pd.jit.code, *pd.jit.artifact, *args, handle.getStream());
    }

private:
    ConvKernel _kernel;
};

} // namespace

void resetJitkcConvModuleCache()
{
    resetJitkcPrebuiltCaches();
}

void registerJitkcConvIgemmSymbols(SymbolScope<Handle>& scope)
{
    static const DispatchHandler s_handler(ConvKernel::IGEMM);
    scope.add("jitkc.conv_fwd_igemm_wmma.graph_match", &graphMatchesIgemm);
    scope.add("jitkc.conv_fwd_igemm_wmma.kernel_match", &kernelMatchesIgemm);
    scope.add("jitkc.conv_fwd_igemm_wmma.score", &scoreIgemm);
    scope.add("jitkc.conv_fwd_igemm_wmma.dispatch", &s_handler);
}

void registerJitkcConvDwSymbols(SymbolScope<Handle>& scope)
{
    static const DispatchHandler s_handler(ConvKernel::DEPTHWISE);
    scope.add("jitkc.conv_fwd_dw_rowtile.graph_match", &graphMatchesDw);
    scope.add("jitkc.conv_fwd_dw_rowtile.kernel_match", &kernelMatchesDw);
    scope.add("jitkc.conv_fwd_dw_rowtile.score", &scoreDw);
    scope.add("jitkc.conv_fwd_dw_rowtile.dispatch", &s_handler);
}

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
