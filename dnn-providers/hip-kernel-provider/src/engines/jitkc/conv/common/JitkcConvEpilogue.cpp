// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include "engines/jitkc/conv/common/JitkcConvEpilogue.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>

#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/pointwise_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_plugin_sdk/PluginDeviceBuffers.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>

#include "engines/kernel_ingestor_engine/packs/PackFeatures.hpp"

namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv
{

namespace
{

namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;
using data_objects::DataType;
using data_objects::PointwiseMode;
using hipdnn_plugin_sdk::ingestor::MatchContext;

const data_objects::TensorAttributes* tensorOf(const MatchContext& context, int64_t uid)
{
    const auto& tensors = context.graph.getTensorMap();
    const auto found = tensors.find(uid);
    return found == tensors.end() ? nullptr : found->second;
}

bool isFloatType(DataType dataType)
{
    return dataType == DataType::FLOAT || dataType == DataType::HALF
           || dataType == DataType::BFLOAT16;
}

int64_t elementBytes(DataType dataType)
{
    return dataType == DataType::FLOAT ? 4 : 2;
}

const char* jitkcTypeName(DataType dataType)
{
    if(dataType == DataType::FLOAT)
    {
        return "f32";
    }
    return dataType == DataType::HALF ? "f16" : "bf16";
}

bool ragged(const data_objects::TensorAttributes& tensor)
{
    return tensor.ragged_offset_tensor_uid().has_value() || tensor.ragged_offset_multiplier() != 1;
}

std::vector<int64_t> dimsOf(const data_objects::TensorAttributes& tensor)
{
    return tensor.dims() != nullptr
               ? std::vector<int64_t>(tensor.dims()->begin(), tensor.dims()->end())
               : std::vector<int64_t>{};
}

std::vector<int64_t> stridesOf(const data_objects::TensorAttributes& tensor)
{
    return tensor.strides() != nullptr
               ? std::vector<int64_t>(tensor.strides()->begin(), tensor.strides()->end())
               : std::vector<int64_t>{};
}

template <typename Optional>
bool nanValue(const Optional& value)
{
    return value.has_value() && std::isnan(*value);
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

const char* binaryOp(PointwiseMode mode)
{
    switch(mode)
    {
    case PointwiseMode::ADD:
        return "add";
    case PointwiseMode::SUB:
        return "sub";
    case PointwiseMode::MUL:
        return "mul";
    case PointwiseMode::DIV:
        return "div";
    case PointwiseMode::MIN_OP:
        return "min";
    case PointwiseMode::MAX_OP:
        return "max";
    default:
        return nullptr;
    }
}

/// The fusion op of a unary mode without attributes; null for any other mode.
const char* plainUnaryOp(PointwiseMode mode)
{
    switch(mode)
    {
    case PointwiseMode::GELU_FWD:
        return "gelu_erf";
    case PointwiseMode::GELU_APPROX_TANH_FWD:
        return "gelu_tanh";
    case PointwiseMode::SIGMOID_FWD:
        return "sigmoid";
    case PointwiseMode::TANH_FWD:
        return "tanh";
    case PointwiseMode::ABS:
        return "abs";
    case PointwiseMode::NEG:
        return "neg";
    case PointwiseMode::EXP:
        return "exp";
    case PointwiseMode::LOG:
        return "log";
    case PointwiseMode::SQRT:
        return "sqrt";
    case PointwiseMode::RSQRT:
        return "rsqrt";
    case PointwiseMode::RECIPROCAL:
        return "recip";
    case PointwiseMode::ERF:
        return "erf";
    case PointwiseMode::IDENTITY:
        return "identity";
    default:
        return nullptr;
    }
}

class ChainParser
{
public:
    ChainParser(const MatchContext& context, std::vector<int64_t> outputDims)
        : _context(context)
        , _dims(std::move(outputDims))
    {
    }

    std::string parse(uint32_t convNodeIndex, int64_t convOutputUid)
    {
        const auto& graph = _context.graph;
        const uint32_t nodes = graph.nodeCount();
        _epilogue.convOutputUid = convOutputUid;
        _epilogue.outputUid = convOutputUid;
        if(nodes <= 1)
        {
            return {};
        }
        if(nodes - 1 > MAX_EPILOGUE_NODES)
        {
            return "more than " + std::to_string(MAX_EPILOGUE_NODES) + " pointwise nodes";
        }
        std::vector<bool> used(nodes, false);
        used.at(convNodeIndex) = true;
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
            uint32_t at = 0;
            if(auto e = consumer(current, used, at); !e.empty())
            {
                return e;
            }
            used.at(at) = true;
            const auto& node = graph.getNodeWrapper(at);
            const auto& pw = node.attributesAs<data_objects::PointwiseAttributes>();
            EpilogueStep s;
            DataType operandType = DataType::UNSET;
            if(auto e = stepOf(pw, current, s, operandType); !e.empty())
            {
                return e;
            }
            if(_epilogue.operands.size() > MAX_EPILOGUE_OPERANDS
               || _epilogue.scalars.size() > MAX_EPILOGUE_SCALARS)
            {
                return "too many fused operands";
            }
            const int64_t out = pw.out_0_tensor_uid();
            if(std::find(chain.begin(), chain.end(), out) != chain.end())
            {
                return "a pointwise node writes a tensor of the chain twice";
            }
            const auto* outTensor = tensorOf(_context, out);
            if(outTensor == nullptr)
            {
                return "a pointwise output is missing";
            }
            if(!computeTypeServed(node.computeDataType(), operandType, outTensor->data_type()))
            {
                return "a pointwise node's compute type is not f32 (or its operand's or output's "
                       "16-bit type)";
            }
            _epilogue.steps.push_back(std::move(s));
            chain.push_back(out);
            current = out;
        }
        for(const auto& operand : _epilogue.operands)
        {
            if(operand.uid == current)
            {
                return "the chain reads the tensor it writes";
            }
        }
        _epilogue.outputUid = current;
        return {};
    }

    ConvEpilogue take()
    {
        return std::move(_epilogue);
    }

private:
    /// The one pointwise node reading @p current, in @p at.
    std::string consumer(int64_t current, const std::vector<bool>& used, uint32_t& at) const
    {
        const auto& graph = _context.graph;
        bool found = false;
        for(uint32_t i = 0; i < graph.nodeCount(); ++i)
        {
            if(used.at(i))
            {
                continue;
            }
            const auto& node = graph.getNodeWrapper(i);
            if(node.attributesType() != data_objects::NodeAttributes::PointwiseAttributes)
            {
                return "a node other than the convolution and pointwise nodes";
            }
            const auto& candidate = node.attributesAs<data_objects::PointwiseAttributes>();
            if(candidate.in_0_tensor_uid() == current
               || (candidate.in_1_tensor_uid().has_value()
                   && *candidate.in_1_tensor_uid() == current))
            {
                if(found)
                {
                    return "the running value feeds two nodes (not a chain)";
                }
                found = true;
                at = i;
            }
        }
        return found ? std::string() : "a pointwise node does not consume the previous result";
    }

    int addValue(float value)
    {
        EpilogueScalar scalar;
        scalar.value = value;
        _epilogue.scalars.push_back(scalar);
        return static_cast<int>(_epilogue.scalars.size() - 1);
    }

    /// One pointwise node as a step; empty on success.
    std::string stepOf(const data_objects::PointwiseAttributes& pw,
                       int64_t current,
                       EpilogueStep& s,
                       DataType& operandType)
    {
        if(pw.in_2_tensor_uid().has_value() || pw.axis_tensor_uid().has_value())
        {
            return "a pointwise node with in_2 or axis";
        }
        const auto mode = pw.operation();
        if(mode != PointwiseMode::RELU_FWD
           && (pw.relu_lower_clip().has_value() || pw.relu_upper_clip().has_value()
               || pw.relu_lower_clip_slope().has_value()))
        {
            return "relu attributes on a non-relu node";
        }
        if((mode != PointwiseMode::SWISH_FWD && pw.swish_beta().has_value())
           || (mode != PointwiseMode::ELU_FWD && pw.elu_alpha().has_value())
           || (mode != PointwiseMode::SOFTPLUS_FWD && pw.softplus_beta().has_value()))
        {
            return "an activation attribute on a node of another mode";
        }
        if(nanValue(pw.relu_lower_clip()) || nanValue(pw.relu_upper_clip())
           || nanValue(pw.relu_lower_clip_slope()) || nanValue(pw.swish_beta())
           || nanValue(pw.elu_alpha()) || nanValue(pw.softplus_beta()))
        {
            return "a NaN activation attribute";
        }
        if(const char* binary = binaryOp(mode))
        {
            if(!pw.in_1_tensor_uid().has_value())
            {
                return std::string("binary ") + binary + " without in_1";
            }
            const int64_t in0 = pw.in_0_tensor_uid();
            const int64_t in1 = *pw.in_1_tensor_uid();
            if(in0 == current && in1 == current)
            {
                return "a binary node reading the running value twice";
            }
            s.op = binary;
            s.reverse = in1 == current; // rhs op v
            return addBinaryInput(in0 == current ? in1 : in0, s, operandType);
        }
        if(pw.in_0_tensor_uid() != current || pw.in_1_tensor_uid().has_value())
        {
            return "a unary node with a second input";
        }
        if(const char* plain = plainUnaryOp(mode))
        {
            s.op = plain;
            return {};
        }
        switch(mode)
        {
        case PointwiseMode::RELU_FWD:
        {
            s.op = "relu";
            const float lo = pw.relu_lower_clip().value_or(0.0F);
            const float slope = pw.relu_lower_clip_slope().value_or(0.0F);
            // Plain relu keeps the one-max form; clipped or leaky relu reads its values as params.
            if(lo != 0.0F || slope != 0.0F)
            {
                s.attrs.emplace_back("lo", addValue(lo));
                s.attrs.emplace_back("slope", addValue(slope));
            }
            if(pw.relu_upper_clip().has_value())
            {
                s.attrs.emplace_back("hi", addValue(*pw.relu_upper_clip()));
            }
            return {};
        }
        case PointwiseMode::SWISH_FWD:
            s.op = "swish";
            s.attrs.emplace_back("beta", addValue(pw.swish_beta().value_or(1.0F)));
            return {};
        case PointwiseMode::ELU_FWD:
            s.op = "elu";
            s.attrs.emplace_back("alpha", addValue(pw.elu_alpha().value_or(1.0F)));
            return {};
        case PointwiseMode::SOFTPLUS_FWD:
        {
            const float beta = pw.softplus_beta().value_or(1.0F);
            if(!(beta > 0.0F) || std::isinf(beta))
            {
                return "softplus beta is not finite and positive";
            }
            s.op = "softplus";
            s.attrs.emplace_back("beta", addValue(beta));
            return {};
        }
        default:
            break;
        }
        return std::string("pointwise mode ") + data_objects::EnumNamePointwiseMode(mode)
               + " is not in the fusion vocabulary";
    }

    /// The non-chain input of a binary node, as a tensor operand or a value; empty on success.
    std::string addBinaryInput(int64_t uid, EpilogueStep& step, DataType& inputType)
    {
        const auto* t = tensorOf(_context, uid);
        if(t == nullptr || t->virtual_() || ragged(*t) || t->dims() == nullptr)
        {
            return "a binary operand is virtual, ragged or missing (only chain results may be "
                   "virtual)";
        }
        inputType = t->data_type();
        const auto dims = dimsOf(*t);
        if(hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(t))
        {
            return addHostScalar(*t, uid, dims, step);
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
            return "a tensor operand is not f32, f16 or bf16, or is aligned to less than an "
                   "element";
        }
        const auto strides = stridesOf(*t);
        if(strides.size() != dims.size()
           || std::any_of(strides.begin(), strides.end(), [](int64_t v) { return v < 0; }))
        {
            return "a tensor operand has malformed strides";
        }
        bool allOnes = true;
        bool perChannel = true;
        bool full = true;
        int64_t largest = 0;
        for(size_t a = 0; a < dims.size(); ++a)
        {
            allOnes = allOnes && dims[a] == 1;
            perChannel = perChannel && (a == 1 ? dims[a] == _dims[1] : dims[a] == 1);
            full = full && dims[a] == _dims[a];
            // checkedMultiply refuses a zero factor: an extent of 1 or a stride of 0 adds nothing.
            const auto term = dims[a] == 1 || strides[a] == 0
                                  ? std::optional<int64_t>(0)
                                  : pack_features::checkedMultiply(dims[a] - 1, strides[a]);
            if(!term.has_value() || __builtin_add_overflow(largest, *term, &largest))
            {
                return "a tensor operand's offsets overflow 64 bits";
            }
        }
        EpilogueOperand operand;
        operand.uid = uid;
        operand.dataType = t->data_type();
        operand.largestOffset = largest;
        if(allOnes)
        {
            operand.form = EpilogueOperand::Form::ELEMENT0;
        }
        else if(perChannel)
        {
            operand.form = EpilogueOperand::Form::PER_CHANNEL;
            operand.channelStride = strides[1];
        }
        else if(full)
        {
            operand.form = EpilogueOperand::Form::PER_ELEMENT;
            // (n, k, spatial...) padded to (n, k, d, h, w): stride 0 on a missing spatial axis.
            const size_t missing = 5 - dims.size();
            operand.strides.at(0) = strides[0];
            operand.strides.at(1) = strides[1];
            for(size_t a = 2; a < dims.size(); ++a)
            {
                operand.strides.at(a + missing) = strides[a];
            }
        }
        else
        {
            return "a tensor operand broadcasts over an axis pattern other than per channel, "
                   "per element or one element";
        }
        _epilogue.operands.push_back(operand);
        step.operand = static_cast<int>(_epilogue.operands.size() - 1);
        return {};
    }

    std::string addHostScalar(const data_objects::TensorAttributes& tensor,
                              int64_t uid,
                              const std::vector<int64_t>& dims,
                              EpilogueStep& step)
    {
        if(!std::all_of(dims.begin(), dims.end(), [](int64_t extent) { return extent == 1; }))
        {
            return "a host scalar operand has more than one element";
        }
        if(!isFloatType(tensor.data_type()) && tensor.data_type() != DataType::DOUBLE)
        {
            return "a host scalar operand is not floating point";
        }
        EpilogueScalar scalar;
        try
        {
            const auto operand = hipdnn_plugin_sdk::makeScalarOperand(
                _context.graph.getTensorMap(), uid, "conv epilogue scalar");
            if(operand.isRuntimeUserSupplied)
            {
                scalar.runtime = operand;
            }
            else
            {
                scalar.value
                    = static_cast<float>(hipdnn_plugin_sdk::toDouble(operand.bakedDefault));
            }
        }
        catch(const hipdnn_plugin_sdk::HipdnnPluginException& e)
        {
            return std::string("host scalar operand: ") + e.what();
        }
        _epilogue.scalars.push_back(scalar);
        step.scalar = static_cast<int>(_epilogue.scalars.size() - 1);
        return {};
    }

    const MatchContext& _context;
    std::vector<int64_t> _dims;
    ConvEpilogue _epilogue;
};

} // namespace

std::string ConvEpilogue::text() const
{
    std::string ops;
    for(const auto& s : steps)
    {
        ops += (ops.empty() ? "" : ">") + s.op;
    }
    return ops;
}

std::optional<ConvEpilogue> parseConvEpilogue(const MatchContext& context,
                                              uint32_t convNodeIndex,
                                              int64_t convOutputUid,
                                              const std::vector<int64_t>& outputDims,
                                              std::string* why)
{
    ChainParser parser(context, outputDims);
    if(const auto e = parser.parse(convNodeIndex, convOutputUid); !e.empty())
    {
        if(why != nullptr)
        {
            *why = "fusion: " + e;
        }
        return std::nullopt;
    }
    return parser.take();
}

std::string fusionRequest(const ConvEpilogue& epilogue, const EpilogueHook& hook)
{
    if(epilogue.empty())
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
    for(size_t i = 0; i < epilogue.operands.size(); ++i)
    {
        const auto& o = epilogue.operands[i];
        const std::string t = "t" + std::to_string(i);
        addParam(t, std::string("ptr<") + jitkcTypeName(o.dataType) + ",global>");
        if(o.form == EpilogueOperand::Form::PER_ELEMENT)
        {
            for(const auto& coord : hook.coords)
            {
                std::string name = t;
                name += "_s";
                name += coord;
                addParam(name, hook.strideType);
            }
        }
    }
    for(size_t i = 0; i < epilogue.scalars.size(); ++i)
    {
        addParam("s" + std::to_string(i), "f32");
    }
    for(size_t si = 0; si < epilogue.steps.size(); ++si)
    {
        const auto& s = epilogue.steps[si];
        ops << (si != 0 ? "," : "") << R"({"op":")" << s.op << '"';
        if(s.operand >= 0)
        {
            const auto& o = epilogue.operands.at(static_cast<size_t>(s.operand));
            const std::string t = "t" + std::to_string(s.operand);
            ops << R"(,"rhs":{"param":")" << t << '"';
            switch(o.form)
            {
            case EpilogueOperand::Form::ELEMENT0:
                ops << R"(,"index":[])";
                break;
            case EpilogueOperand::Form::PER_CHANNEL:
                ops << R"(,"index":[")" << hook.coords.at(1) << R"("],"strides":[)"
                    << o.channelStride << "]";
                break;
            case EpilogueOperand::Form::PER_ELEMENT:
            {
                ops << R"(,"index":[)";
                for(size_t c = 0; c < hook.coords.size(); ++c)
                {
                    ops << (c != 0 ? "," : "") << '"' << hook.coords.at(c) << '"';
                }
                ops << R"(],"strides":[)";
                for(size_t c = 0; c < hook.coords.size(); ++c)
                {
                    ops << (c != 0 ? "," : "") << '"' << t << "_s" << hook.coords.at(c) << '"';
                }
                ops << "]";
                break;
            }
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
    return R"({"schema":"jitkc.fusion/v0","params":[)" + params.str() + R"(],"hooks":{")"
           + hook.name + R"(":[)" + ops.str() + "]}}";
}

void bindEpilogueFixedArgs(const ConvEpilogue& epilogue,
                           const EpilogueHook& hook,
                           jitkcArgs_t& args)
{
    for(size_t i = 0; i < epilogue.operands.size(); ++i)
    {
        const auto& o = epilogue.operands[i];
        if(o.form == EpilogueOperand::Form::PER_ELEMENT)
        {
            const std::string t = "t" + std::to_string(i);
            for(size_t c = 0; c < hook.coords.size(); ++c)
            {
                jitkcArgsSetInt(&args, (t + "_s" + hook.coords.at(c)).c_str(), o.strides.at(c));
            }
        }
    }
    for(size_t i = 0; i < epilogue.scalars.size(); ++i)
    {
        const auto& s = epilogue.scalars[i];
        if(!s.runtime.has_value())
        {
            jitkcArgsSetFloat(&args, epilogueScalarParam(i).c_str(), static_cast<double>(s.value));
        }
    }
}

int64_t epilogueOperandOffsetBytes(const EpilogueOperand& operand, int64_t firstImage)
{
    if(operand.form != EpilogueOperand::Form::PER_ELEMENT || firstImage == 0)
    {
        return 0;
    }
    return firstImage * operand.strides[0] * elementBytes(operand.dataType);
}

std::vector<std::string> epiloguePointerParams(const ConvEpilogue& epilogue)
{
    std::vector<std::string> params;
    params.reserve(epilogue.operands.size());
    for(size_t i = 0; i < epilogue.operands.size(); ++i)
    {
        params.push_back("t" + std::to_string(i));
    }
    return params;
}

std::vector<size_t> epilogueRuntimeScalars(const ConvEpilogue& epilogue)
{
    std::vector<size_t> indices;
    for(size_t i = 0; i < epilogue.scalars.size(); ++i)
    {
        if(epilogue.scalars[i].runtime.has_value())
        {
            indices.push_back(i);
        }
    }
    return indices;
}

std::string epilogueScalarParam(size_t index)
{
    return "s" + std::to_string(index);
}

float epilogueScalarValue(const EpilogueScalar& scalar,
                          const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                          uint32_t numDeviceBuffers)
{
    if(!scalar.runtime.has_value())
    {
        return scalar.value;
    }
    return static_cast<float>(hipdnn_plugin_sdk::toDouble(
        hipdnn_plugin_sdk::resolveScalarOperand(*scalar.runtime, deviceBuffers, numDeviceBuffers)));
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
