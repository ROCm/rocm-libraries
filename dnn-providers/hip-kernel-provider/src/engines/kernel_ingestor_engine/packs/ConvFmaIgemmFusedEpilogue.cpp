// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include "engines/kernel_ingestor_engine/packs/ConvFmaIgemmFusedEpilogue.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <string>
#include <utility>

#include <hipdnn_flatbuffers_sdk/data_objects/pointwise_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>

#include "engines/kernel_ingestor_engine/IngestorLaunchRestore.hpp"
#include "engines/kernel_ingestor_engine/serialization/IngestorPlanRefusal.hpp"

namespace hip_kernel_provider::kernel_ingestor_engine::conv_fma_igemm
{

namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;
using hipdnn_plugin_sdk::ingestor::MatchContext;
using hipdnn_plugin_sdk::ingestor::MetadataValues;
using hipdnn_plugin_sdk::ingestor::SavedLaunchInputs;

namespace
{

constexpr std::string_view B_UID_VALUE = "b.uid";
constexpr std::string_view R_UID_VALUE = "r.uid";
constexpr std::string_view RESIDUAL_AFTER_ACTIVATION_VALUE = "residual_after_activation";
constexpr std::string_view ACTIVATION_VALUE = "activation";
constexpr std::array<std::string_view, 3> ACTIVATION_PARAMETER_VALUES{
    "activation.p0", "activation.p1", "activation.p2"};

/// The pointwise modes the kernels apply, and the kernels' number for each.
struct ServedActivation
{
    data_objects::PointwiseMode pointwise;
    ActivationMode kernel;
};
constexpr std::array<ServedActivation, 9> SERVED_ACTIVATIONS{{
    {data_objects::PointwiseMode::RELU_FWD, ActivationMode::RELU},
    {data_objects::PointwiseMode::SIGMOID_FWD, ActivationMode::SIGMOID},
    {data_objects::PointwiseMode::TANH_FWD, ActivationMode::TANH},
    {data_objects::PointwiseMode::ELU_FWD, ActivationMode::ELU},
    {data_objects::PointwiseMode::GELU_FWD, ActivationMode::GELU},
    {data_objects::PointwiseMode::GELU_APPROX_TANH_FWD, ActivationMode::GELU_APPROX_TANH},
    {data_objects::PointwiseMode::SWISH_FWD, ActivationMode::SWISH},
    {data_objects::PointwiseMode::SOFTPLUS_FWD, ActivationMode::SOFTPLUS},
    {data_objects::PointwiseMode::IDENTITY, ActivationMode::IDENTITY},
}};

std::optional<ActivationMode> kernelMode(data_objects::PointwiseMode mode)
{
    for(const auto& served : SERVED_ACTIVATIONS)
    {
        if(served.pointwise == mode)
        {
            return served.kernel;
        }
    }
    return std::nullopt;
}

std::optional<data_objects::PointwiseMode> pointwiseMode(ActivationMode mode)
{
    for(const auto& served : SERVED_ACTIVATIONS)
    {
        if(served.kernel == mode)
        {
            return served.pointwise;
        }
    }
    return std::nullopt;
}

/// Whether @p activation is one the kernels compute as the reference does: finite parameters,
/// and a nonzero softplus beta (the reference divides by it).
bool isServable(const Activation& activation)
{
    if(!std::isfinite(activation.p0) || !std::isfinite(activation.p1)
       || !std::isfinite(activation.p2))
    {
        return false;
    }
    return activation.mode != ActivationMode::SOFTPLUS || activation.p0 != 0.0F;
}

/// The activation of a unary pointwise node, with the parameters an unset attribute takes in
/// hipDNN's reference: lower clip 0, upper clip the largest float, slope 0, and alpha / beta 1.
std::optional<Activation> activationOf(const data_objects::PointwiseAttributes& node)
{
    const auto mode = kernelMode(node.operation());
    if(!mode)
    {
        return std::nullopt;
    }
    Activation activation;
    activation.mode = *mode;
    switch(*mode)
    {
    case ActivationMode::RELU:
        activation.p0 = node.relu_lower_clip().value_or(0.0F);
        activation.p1 = node.relu_upper_clip().value_or(std::numeric_limits<float>::max());
        activation.p2 = node.relu_lower_clip_slope().value_or(0.0F);
        break;
    case ActivationMode::ELU:
        activation.p0 = node.elu_alpha().value_or(1.0F);
        break;
    case ActivationMode::SWISH:
        activation.p0 = node.swish_beta().value_or(1.0F);
        break;
    case ActivationMode::SOFTPLUS:
        activation.p0 = node.softplus_beta().value_or(1.0F);
        break;
    default:
        break;
    }
    if(!isServable(activation))
    {
        return std::nullopt;
    }
    return activation;
}

bool sameDims(const data_objects::TensorAttributes& a, const data_objects::TensorAttributes& b)
{
    const auto* aDims = a.dims();
    const auto* bDims = b.dims();
    if(aDims == nullptr || bDims == nullptr || aDims->size() != bDims->size())
    {
        return false;
    }
    for(flatbuffers::uoffset_t i = 0; i < aDims->size(); ++i)
    {
        if(aDims->Get(i) != bDims->Get(i))
        {
            return false;
        }
    }
    return true;
}

/// An intermediate the kernel keeps in registers: virtual, the shape of the final output, and
/// either fp32 or the data dtype (the kernel keeps it in fp32 either way).
bool isFusedIntermediate(const data_objects::TensorAttributes& tensor,
                         const data_objects::TensorAttributes& output)
{
    return tensor.virtual_() && sameDims(tensor, output)
           && (tensor.data_type() == data_objects::DataType::FLOAT
               || tensor.data_type() == output.data_type());
}

/// A device tensor of @p problem's dtype holding one value per output channel: dims
/// (1, K, 1...) of the convolution's rank, the channels contiguous.
bool isChannelBias(const data_objects::TensorAttributes& bias,
                   const ConvProblem& problem,
                   flatbuffers::uoffset_t rank)
{
    if(bias.virtual_() || hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(&bias)
       || bias.data_type() != problem.dtype)
    {
        return false;
    }
    const auto* dims = bias.dims();
    const auto* strides = bias.strides();
    if(dims == nullptr || strides == nullptr || dims->size() != rank || strides->size() != rank)
    {
        return false;
    }
    for(flatbuffers::uoffset_t i = 0; i < rank; ++i)
    {
        if(dims->Get(i) != (i == 1 ? int64_t{problem.k} : 1))
        {
            return false;
        }
    }
    return strides->Get(1) == 1;
}

/// A device tensor of the output's dims, strides and dtype: what the kernels read at the
/// output's offsets.
bool isResidual(const data_objects::TensorAttributes& residual,
                const data_objects::TensorAttributes& output)
{
    if(residual.virtual_() || hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(&residual)
       || residual.data_type() != output.data_type() || !sameDims(residual, output))
    {
        return false;
    }
    const auto* strides = residual.strides();
    const auto* outputStrides = output.strides();
    if(strides == nullptr || outputStrides == nullptr || strides->size() != outputStrides->size())
    {
        return false;
    }
    for(flatbuffers::uoffset_t i = 0; i < strides->size(); ++i)
    {
        if(strides->Get(i) != outputStrides->Get(i))
        {
            return false;
        }
    }
    return true;
}

} // namespace

std::optional<ConvEpilogueMatch> matchConvBiasActivation(const MatchContext& context)
{
    if(!context.graph.isValid() || context.graph.getGraph().is_override_shape_enabled())
    {
        return std::nullopt;
    }
    // conv -> ADD(bias) -> activation, or conv -> activation.
    const uint32_t nodes = context.graph.nodeCount();
    if(nodes != 2 && nodes != 3)
    {
        return std::nullopt;
    }
    const data_objects::ConvolutionFwdAttributes* conv = nullptr;
    std::vector<const data_objects::PointwiseAttributes*> pointwise;
    for(uint32_t i = 0; i < nodes; ++i)
    {
        const auto& node = context.graph.getNodeWrapper(i);
        if(node.attributes() == nullptr)
        {
            return std::nullopt;
        }
        // The kernels accumulate the convolution and apply the activation in fp32, so a graph
        // that asks for another compute type for either is declined rather than computed at a
        // different precision. The ADD's compute type is not checked: the kernels add the bias
        // in fp32, at least as precise as any type the ADD asks for, and the 16-bit bias graphs
        // of the shared bundles ask for the data dtype there.
        if(node.attributesType() == data_objects::NodeAttributes::ConvolutionFwdAttributes
           && node.computeDataType() == data_objects::DataType::FLOAT)
        {
            conv = &node.attributesAs<data_objects::ConvolutionFwdAttributes>();
        }
        else if(node.attributesType() == data_objects::NodeAttributes::PointwiseAttributes)
        {
            const auto& attributes = node.attributesAs<data_objects::PointwiseAttributes>();
            if(attributes.operation() != data_objects::PointwiseMode::ADD
               && node.computeDataType() != data_objects::DataType::FLOAT)
            {
                return std::nullopt;
            }
            pointwise.push_back(&attributes);
        }
    }
    if(conv == nullptr || pointwise.size() != nodes - 1)
    {
        return std::nullopt;
    }

    // With a bias, one pointwise node is the ADD of the bias and the other the activation that
    // reads its sum; without one, the activation reads the convolution output.
    const int64_t convOutUid = conv->y_tensor_uid();
    const data_objects::PointwiseAttributes* add = nullptr;
    const auto* act = pointwise[0];
    if(nodes == 3)
    {
        add = pointwise[0];
        act = pointwise[1];
        if(act->operation() == data_objects::PointwiseMode::ADD)
        {
            std::swap(add, act);
        }
        if(add->operation() != data_objects::PointwiseMode::ADD
           || !add->in_1_tensor_uid().has_value() || add->in_2_tensor_uid().has_value())
        {
            return std::nullopt;
        }
    }
    const int64_t actInUid = add != nullptr ? add->out_0_tensor_uid() : convOutUid;
    if(act->in_1_tensor_uid().has_value() || act->in_2_tensor_uid().has_value()
       || act->in_0_tensor_uid() != actInUid)
    {
        return std::nullopt;
    }
    const auto activation = activationOf(*act);
    if(!activation)
    {
        return std::nullopt;
    }

    ConvEpilogueMatch matched;
    const data_objects::TensorAttributes* sum = nullptr;
    if(add != nullptr)
    {
        // One ADD operand is the convolution output, the other the bias, in either order.
        const int64_t in0 = add->in_0_tensor_uid();
        const int64_t in1 = *add->in_1_tensor_uid();
        if((in0 == convOutUid) == (in1 == convOutUid))
        {
            return std::nullopt;
        }
        matched.bUid = in0 == convOutUid ? in1 : in0;
        matched.b = findTensor(context, *matched.bUid);
        sum = findTensor(context, actInUid);
        if(matched.b == nullptr || sum == nullptr)
        {
            return std::nullopt;
        }
    }
    matched.conv = conv;
    matched.activation = *activation;
    matched.yUid = act->out_0_tensor_uid();
    matched.x = findTensor(context, conv->x_tensor_uid());
    matched.w = findTensor(context, conv->w_tensor_uid());
    matched.y = findTensor(context, matched.yUid);
    const auto* convOut = findTensor(context, convOutUid);
    if(matched.x == nullptr || matched.w == nullptr || matched.y == nullptr || convOut == nullptr)
    {
        return std::nullopt;
    }

    // Neither the convolution output nor the biased sum is stored, and nothing else reads them.
    if(!isFusedIntermediate(*convOut, *matched.y)
       || (sum != nullptr && !isFusedIntermediate(*sum, *matched.y)))
    {
        return std::nullopt;
    }

    // The convolution as the kernel runs it, with the activation output as its stored output.
    const ConvAttributes attributes{conv->conv_mode(),
                                    conv->stride(),
                                    conv->dilation(),
                                    conv->pre_padding(),
                                    conv->post_padding()};
    const auto problem = convProblem(*matched.x, *matched.w, *matched.y, attributes);
    if(!problem
       || (matched.b != nullptr && !isChannelBias(*matched.b, *problem, matched.x->dims()->size())))
    {
        return std::nullopt;
    }
    matched.problem = *problem;
    return matched;
}

std::optional<ConvResidualMatch> matchConvResidual(const MatchContext& context)
{
    if(!context.graph.isValid() || context.graph.getGraph().is_override_shape_enabled())
    {
        return std::nullopt;
    }
    // conv, then a chain of one to three pointwise nodes: [ADD(bias)], ADD(residual) and an
    // optional activation before or after it.
    const uint32_t nodes = context.graph.nodeCount();
    if(nodes < 2 || nodes > 4)
    {
        return std::nullopt;
    }
    const data_objects::ConvolutionFwdAttributes* conv = nullptr;
    std::vector<const data_objects::PointwiseAttributes*> pointwise;
    for(uint32_t i = 0; i < nodes; ++i)
    {
        const auto& node = context.graph.getNodeWrapper(i);
        if(node.attributes() == nullptr)
        {
            return std::nullopt;
        }
        // As in matchConvBiasActivation: the convolution and the activation must ask for fp32;
        // the ADDs' compute type is not checked (the kernels add in fp32).
        if(node.attributesType() == data_objects::NodeAttributes::ConvolutionFwdAttributes
           && node.computeDataType() == data_objects::DataType::FLOAT)
        {
            conv = &node.attributesAs<data_objects::ConvolutionFwdAttributes>();
        }
        else if(node.attributesType() == data_objects::NodeAttributes::PointwiseAttributes)
        {
            const auto& attributes = node.attributesAs<data_objects::PointwiseAttributes>();
            if(attributes.operation() != data_objects::PointwiseMode::ADD
               && node.computeDataType() != data_objects::DataType::FLOAT)
            {
                return std::nullopt;
            }
            pointwise.push_back(&attributes);
        }
    }
    if(conv == nullptr || pointwise.size() != nodes - 1)
    {
        return std::nullopt;
    }

    // Walk the chain from the convolution output: each step is the one pointwise node that reads
    // the previous output.
    struct Step
    {
        const data_objects::PointwiseAttributes* node;
        /// The other operand of an ADD.
        std::optional<int64_t> operand;
    };
    std::vector<Step> chain;
    std::vector<int64_t> intermediates{conv->y_tensor_uid()};
    int64_t current = conv->y_tensor_uid();
    while(true)
    {
        const data_objects::PointwiseAttributes* next = nullptr;
        for(const auto* node : pointwise)
        {
            const bool reads = node->in_0_tensor_uid() == current
                               || (node->in_1_tensor_uid() && *node->in_1_tensor_uid() == current);
            if(reads)
            {
                if(next != nullptr)
                {
                    return std::nullopt;
                }
                next = node;
            }
        }
        if(next == nullptr)
        {
            break;
        }
        if(next->in_2_tensor_uid().has_value())
        {
            return std::nullopt;
        }
        Step step{next, std::nullopt};
        if(next->operation() == data_objects::PointwiseMode::ADD)
        {
            if(!next->in_1_tensor_uid().has_value())
            {
                return std::nullopt;
            }
            const int64_t in0 = next->in_0_tensor_uid();
            const int64_t in1 = *next->in_1_tensor_uid();
            if((in0 == current) == (in1 == current))
            {
                return std::nullopt;
            }
            step.operand = in0 == current ? in1 : in0;
        }
        else if(next->in_1_tensor_uid().has_value() || next->in_0_tensor_uid() != current)
        {
            return std::nullopt;
        }
        chain.push_back(step);
        current = next->out_0_tensor_uid();
        intermediates.push_back(current);
        if(chain.size() > pointwise.size())
        {
            return std::nullopt;
        }
    }
    if(chain.size() != pointwise.size())
    {
        return std::nullopt;
    }
    // The last output is what the kernel stores.
    intermediates.pop_back();

    ConvResidualMatch matched;
    auto& epilogue = matched.epilogue;
    epilogue.conv = conv;
    epilogue.yUid = current;
    epilogue.x = findTensor(context, conv->x_tensor_uid());
    epilogue.w = findTensor(context, conv->w_tensor_uid());
    epilogue.y = findTensor(context, epilogue.yUid);
    if(epilogue.x == nullptr || epilogue.w == nullptr || epilogue.y == nullptr)
    {
        return std::nullopt;
    }
    for(const int64_t uid : intermediates)
    {
        const auto* tensor = findTensor(context, uid);
        if(tensor == nullptr || !isFusedIntermediate(*tensor, *epilogue.y))
        {
            return std::nullopt;
        }
    }

    const ConvAttributes attributes{conv->conv_mode(),
                                    conv->stride(),
                                    conv->dilation(),
                                    conv->pre_padding(),
                                    conv->post_padding()};
    const auto problem = convProblem(*epilogue.x, *epilogue.w, *epilogue.y, attributes);
    if(!problem)
    {
        return std::nullopt;
    }
    epilogue.problem = *problem;

    // A bias only as the first step, one residual, at most one activation.
    bool haveResidual = false;
    bool haveActivation = false;
    for(size_t i = 0; i < chain.size(); ++i)
    {
        const auto& step = chain[i];
        if(!step.operand)
        {
            std::optional<Activation> activation;
            if(!haveActivation)
            {
                activation = activationOf(*step.node);
            }
            if(!activation)
            {
                return std::nullopt;
            }
            epilogue.activation = *activation;
            haveActivation = true;
            // A residual not met yet is added after the activation.
            matched.residualAfterActivation = !haveResidual;
            continue;
        }
        const auto* operand = findTensor(context, *step.operand);
        if(operand == nullptr)
        {
            return std::nullopt;
        }
        if(i == 0 && isChannelBias(*operand, *problem, epilogue.x->dims()->size()))
        {
            epilogue.bUid = step.operand;
            epilogue.b = operand;
        }
        else if(!haveResidual && isResidual(*operand, *epilogue.y))
        {
            matched.rUid = *step.operand;
            matched.r = operand;
            haveResidual = true;
        }
        else
        {
            return std::nullopt;
        }
    }
    if(!haveResidual)
    {
        return std::nullopt;
    }
    if(!haveActivation)
    {
        // The kernels apply IDENTITY; where the residual goes does not matter then.
        epilogue.activation = Activation{};
        matched.residualAfterActivation = false;
    }
    return matched;
}

void addResidualLaunchValues(MetadataValues& values, int64_t rUid, bool residualAfterActivation)
{
    values[std::string(R_UID_VALUE)] = rUid;
    values[std::string(RESIDUAL_AFTER_ACTIVATION_VALUE)] = int64_t{residualAfterActivation ? 1 : 0};
}

std::vector<std::string_view> residualLaunchValueNames()
{
    return {R_UID_VALUE, RESIDUAL_AFTER_ACTIVATION_VALUE};
}

ResidualLaunchInputs readResidualLaunchValues(const SavedLaunchInputs& inputs)
{
    ResidualLaunchInputs residual;
    residual.rUid = requireLaunchInt(inputs, R_UID_VALUE);
    residual.residualAfterActivation
        = requireLaunchInt(inputs, RESIDUAL_AFTER_ACTIVATION_VALUE, 0, 1) == 1;
    return residual;
}

void addEpilogueLaunchValues(MetadataValues& values,
                             std::optional<int64_t> bUid,
                             const Activation& activation)
{
    if(bUid)
    {
        values[std::string(B_UID_VALUE)] = *bUid;
    }
    const auto mode = pointwiseMode(activation.mode);
    values[std::string(ACTIVATION_VALUE)]
        = std::string(mode ? data_objects::EnumNamePointwiseMode(*mode) : "");
    const std::array<float, 3> parameters{activation.p0, activation.p1, activation.p2};
    for(size_t i = 0; i < parameters.size(); ++i)
    {
        values[std::string(ACTIVATION_PARAMETER_VALUES[i])] = static_cast<double>(parameters[i]);
    }
}

std::vector<std::string_view> epilogueLaunchValueNames()
{
    std::vector<std::string_view> names{B_UID_VALUE, ACTIVATION_VALUE};
    names.insert(
        names.end(), ACTIVATION_PARAMETER_VALUES.begin(), ACTIVATION_PARAMETER_VALUES.end());
    return names;
}

EpilogueLaunchInputs readEpilogueLaunchValues(const SavedLaunchInputs& inputs)
{
    EpilogueLaunchInputs epilogue;
    if(inputs.values.count(std::string(B_UID_VALUE)) != 0)
    {
        epilogue.bUid = requireLaunchInt(inputs, B_UID_VALUE);
    }

    const auto modeName = requireLaunchString(inputs, ACTIVATION_VALUE);
    std::optional<ActivationMode> mode;
    for(const auto& served : SERVED_ACTIVATIONS)
    {
        if(modeName == data_objects::EnumNamePointwiseMode(served.pointwise))
        {
            mode = served.kernel;
        }
    }
    std::array<double, 3> parameters{};
    for(size_t i = 0; i < parameters.size(); ++i)
    {
        parameters[i] = requireLaunchDouble(inputs, ACTIVATION_PARAMETER_VALUES[i]);
    }
    const auto fitsFloat = [](double value) {
        return std::isfinite(value)
               && std::abs(value) <= static_cast<double>(std::numeric_limits<float>::max());
    };
    if(mode)
    {
        epilogue.activation.mode = *mode;
        epilogue.activation.p0 = static_cast<float>(parameters[0]);
        epilogue.activation.p1 = static_cast<float>(parameters[1]);
        epilogue.activation.p2 = static_cast<float>(parameters[2]);
    }
    if(!mode || !fitsFloat(parameters[0]) || !fitsFloat(parameters[1]) || !fitsFloat(parameters[2])
       || !isServable(epilogue.activation))
    {
        serialization::refuseIngestorPlan(serialization::IngestorPlanRefusal::INCOMPATIBLE,
                                          "launch values of dispatch '" + inputs.dispatchSymbol
                                              + "' give activation '" + modeName
                                              + "' with parameters the fused engines do not serve");
    }
    return epilogue;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv_fma_igemm

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
