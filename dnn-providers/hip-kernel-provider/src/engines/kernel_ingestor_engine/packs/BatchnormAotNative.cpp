// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include <hip/hip_runtime_api.h>

#include <hipdnn_flatbuffers_sdk/data_objects/batchnorm_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/batchnorm_backward_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/batchnorm_inference_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/batchnorm_inference_attributes_variance_ext_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_plugin_sdk/ArchMatch.hpp>
#include <hipdnn_plugin_sdk/PluginDeviceBuffers.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/RuntimePassByValue.hpp>
#include <hipdnn_plugin_sdk/ingestor/IKernelDispatchHandler.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_plugin_sdk/ingestor/SymbolScope.hpp>

#include "compilation/KpackKernelLoader.hpp"
#include "compilation/KpackModuleCache.hpp"
#include "compilation/KpackProgram.hpp"
#include "core/Handle.hpp"
#include "device/ScopedDevice.hpp"
#include "engines/kernel_ingestor_engine/IngestorKernelCode.hpp"
#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "engines/kernel_ingestor_engine/packs/BatchnormAotGeometry.hpp"
#include "engines/kernel_ingestor_engine/packs/BatchnormAotOrder.hpp"

/// @file BatchnormAotNative.cpp
/// hipkernel:Gfx950BatchnormInferAot (both inference node types),
/// hipkernel:Gfx950BatchnormFwdTrainAot and hipkernel:Gfx950BatchnormBwdAot: shape-generic AOT
/// instances of rocKE's batchnorm kernels, one engine per operation (Engine; the hooks are
/// templates over it). A kernel's metadata holds its kind and geometry only and the problem
/// reaches it as AOT arguments, so matching is the launch plan of BatchnormAotGeometry.hpp: a
/// kernel serves a graph exactly when it has a plan there, and the dispatch runs that plan
/// (one to four launches: a statistics pre-pass for a backward graph without saved
/// statistics, a reduce half before an apply half). Helpers -- the reduce halves and the
/// pre-pass kernels -- are instances of the same pack that never match; the plan finds them
/// by their fields. Mirrors rocke/library/builders/common/batchnorm.py.
namespace hip_kernel_provider::kernel_ingestor_engine
{

using namespace hipdnn_plugin_sdk::ingestor;
namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;
namespace bn = batchnorm_aot;

namespace
{

/// One engine this file serves: its target, operation, name (for messages), the native
/// symbols its descriptors name, its binding-token prefix and its kpack module cache. The
/// problem token carries the whole matched problem and binding, so a kernel matcher reads it
/// from what graph_match bound instead of walking the graph again; it is private (`_`).
struct Engine
{
    const bn::Target& target;
    bn::Op op;
    std::string_view name;
    std::string_view graphMatcherSymbol;
    std::string_view kernelMatcherSymbol;
    std::string_view scoreSymbol;
    std::string_view dispatchSymbol;
    std::string_view tokenPrefix;
    std::string_view problemToken;
    compilation::KpackModuleCache& (*moduleCache)();
};

constexpr Engine GFX950_INFER_ENGINE{bn::GFX950,
                                     bn::Op::INFER,
                                     "hipkernel:Gfx950BatchnormInferAot",
                                     "hipkernel.gfx950_batchnorm_infer_aot.graph_match",
                                     "hipkernel.gfx950_batchnorm_infer_aot.kernel_match",
                                     "hipkernel.gfx950_batchnorm_infer_aot.score",
                                     "hipkernel.gfx950_batchnorm_infer_aot.dispatch",
                                     "gfx950_batchnorm_infer",
                                     "_gfx950_batchnorm_infer.problem",
                                     &gfx950BatchnormInferAotKpackModuleCache};
constexpr Engine GFX950_FWD_TRAIN_ENGINE{bn::GFX950,
                                         bn::Op::FWD_TRAIN,
                                         "hipkernel:Gfx950BatchnormFwdTrainAot",
                                         "hipkernel.gfx950_batchnorm_fwd_train_aot.graph_match",
                                         "hipkernel.gfx950_batchnorm_fwd_train_aot.kernel_match",
                                         "hipkernel.gfx950_batchnorm_fwd_train_aot.score",
                                         "hipkernel.gfx950_batchnorm_fwd_train_aot.dispatch",
                                         "gfx950_batchnorm_fwd_train",
                                         "_gfx950_batchnorm_fwd_train.problem",
                                         &gfx950BatchnormFwdTrainAotKpackModuleCache};
constexpr Engine GFX950_BWD_ENGINE{bn::GFX950,
                                   bn::Op::BWD,
                                   "hipkernel:Gfx950BatchnormBwdAot",
                                   "hipkernel.gfx950_batchnorm_bwd_aot.graph_match",
                                   "hipkernel.gfx950_batchnorm_bwd_aot.kernel_match",
                                   "hipkernel.gfx950_batchnorm_bwd_aot.score",
                                   "hipkernel.gfx950_batchnorm_bwd_aot.dispatch",
                                   "gfx950_batchnorm_bwd",
                                   "_gfx950_batchnorm_bwd.problem",
                                   &gfx950BatchnormBwdAotKpackModuleCache};

/// The graph operands a plan can bind, in the adapter's BUFFERS order, then the two scalar
/// operands. A step's BUF / SCALAR argument names one of these.
constexpr std::array<std::string_view, 19> OPERANDS{"x",
                                                    "y",
                                                    "scale",
                                                    "bias",
                                                    "mean",
                                                    "variance",
                                                    "inv_variance",
                                                    "running_mean_in",
                                                    "running_var_in",
                                                    "running_mean_out",
                                                    "running_var_out",
                                                    "saved_mean",
                                                    "saved_inv_variance",
                                                    "dy",
                                                    "dx",
                                                    "dscale",
                                                    "dbias",
                                                    "eps",
                                                    "momentum"};
constexpr size_t EPS_SLOT = 17;
constexpr size_t MOMENTUM_SLOT = 18;

/// The uid each operand is bound to (absent when the graph does not bind it).
using Binding = std::array<std::optional<int64_t>, OPERANDS.size()>;

size_t operandSlot(std::string_view name)
{
    const auto it = std::find(OPERANDS.begin(), OPERANDS.end(), name);
    if(it == OPERANDS.end())
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR, "batchnorm AOT plan names an unknown operand");
    }
    return static_cast<size_t>(it - OPERANDS.begin());
}

struct MatchedProblem
{
    bn::Problem problem;
    Binding binding;
};

const data_objects::TensorAttributes* findTensor(const MatchContext& context, int64_t uid)
{
    const auto& tensors = context.graph.getTensorMap();
    const auto it = tensors.find(uid);
    return it == tensors.end() ? nullptr : it->second;
}

/// Real storage the kernel reads or writes through a pointer, with dims and strides of one
/// rank, declared 16-byte aligned (the kernels' vector accesses; the dispatch checks the
/// pointers too).
const data_objects::TensorAttributes* deviceTensor(const MatchContext& context, int64_t uid)
{
    const auto* tensor = findTensor(context, uid);
    if(tensor == nullptr || tensor->dims() == nullptr || tensor->strides() == nullptr
       || tensor->dims()->size() != tensor->strides()->size() || tensor->virtual_()
       || hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(tensor)
       || tensor->ragged_offset_tensor_uid().has_value() || tensor->alignment() < 16
       || tensor->alignment() % 16 != 0)
    {
        return nullptr;
    }
    for(const auto extent : *tensor->dims())
    {
        if(extent <= 0)
        {
            return nullptr;
        }
    }
    return tensor;
}

/// Whether @p tensor is dense in @p order (outermost axis first). An axis of extent 1 is never
/// stepped along, so its stride is not checked.
bool isPackedIn(const data_objects::TensorAttributes& tensor, const std::vector<size_t>& order)
{
    const auto* dims = tensor.dims();
    const auto* strides = tensor.strides();
    int64_t expected = 1;
    for(auto it = order.rbegin(); it != order.rend(); ++it)
    {
        const auto axis = static_cast<flatbuffers::uoffset_t>(*it);
        const int64_t extent = dims->Get(axis);
        if(extent != 1 && strides->Get(axis) != expected)
        {
            return false;
        }
        if(expected > std::numeric_limits<int64_t>::max() / extent)
        {
            return false;
        }
        expected *= extent;
    }
    return true;
}

/// Channel-first (N, C, spatial...) and channel-last (N, spatial..., C) axis orders of a
/// tensor of rank @p rank.
std::vector<size_t> axisOrder(size_t rank, bn::Layout layout)
{
    std::vector<size_t> order{0};
    if(layout == bn::Layout::NCHW)
    {
        order.push_back(1);
    }
    for(size_t axis = 2; axis < rank; ++axis)
    {
        order.push_back(axis);
    }
    if(layout == bn::Layout::NHWC)
    {
        order.push_back(1);
    }
    return order;
}

bool sameDims(const data_objects::TensorAttributes& lhs, const data_objects::TensorAttributes& rhs)
{
    const auto* a = lhs.dims();
    const auto* b = rhs.dims();
    if(a->size() != b->size())
    {
        return false;
    }
    for(flatbuffers::uoffset_t i = 0; i < a->size(); ++i)
    {
        if(a->Get(i) != b->Get(i))
        {
            return false;
        }
    }
    return true;
}

std::optional<bn::Dtype> dtypeOf(data_objects::DataType type)
{
    switch(type)
    {
    case data_objects::DataType::HALF:
        return bn::Dtype::FP16;
    case data_objects::DataType::BFLOAT16:
        return bn::Dtype::BF16;
    case data_objects::DataType::FLOAT:
        return bn::Dtype::FP32;
    default:
        return std::nullopt;
    }
}

/// A finite f32 value (|value| <= FLT_MAX), non-negative when @p nonNegative: what the
/// kernels can be given for epsilon and momentum.
bool isUsableScalar(double value, bool nonNegative)
{
    return std::isfinite(value)
           && std::fabs(value) <= static_cast<double>(std::numeric_limits<float>::max())
           && (!nonNegative || value >= 0.0);
}

/// Whether @p uid is a scalar operand the kernels can take: one element, classifiable, and a
/// usable value when it is baked into the graph (one supplied at execute is checked at launch).
bool isScalarOperand(const MatchContext& context, int64_t uid, bool nonNegative)
{
    const auto* tensor = findTensor(context, uid);
    if(tensor == nullptr)
    {
        return false;
    }
    if(tensor->dims() != nullptr)
    {
        for(const auto extent : *tensor->dims())
        {
            if(extent != 1)
            {
                return false;
            }
        }
    }
    try
    {
        const auto operand
            = hipdnn_plugin_sdk::makeScalarOperand(context.graph.getTensorMap(), uid, "scalar");
        return operand.isRuntimeUserSupplied
               || isUsableScalar(hipdnn_plugin_sdk::toDouble(operand.bakedDefault), nonNegative);
    }
    catch(const std::exception&)
    {
        // A tensor that holds no host value (a device tensor) is no scalar operand.
        return false;
    }
}

/// Reads the X-shaped tensors of a matched node.
class GraphReader
{
public:
    GraphReader(const MatchContext& context)
        : _context(context)
    {
    }

    /// X: a device tensor of rank 3, 4 or 5, packed channel-first or channel-last, of a
    /// supported dtype. When both read the same memory order (C == 1, or every spatial extent
    /// 1) it is channel-first, as the adapter's graph statement reads it.
    bool readX(int64_t uid)
    {
        _x = deviceTensor(_context, uid);
        if(_x == nullptr || _x->dims()->size() < 3 || _x->dims()->size() > 5
           || !dtypeOf(_x->data_type()))
        {
            return false;
        }
        const auto rank = _x->dims()->size();
        if(isPackedIn(*_x, axisOrder(rank, bn::Layout::NCHW)))
        {
            _layout = bn::Layout::NCHW;
        }
        else if(isPackedIn(*_x, axisOrder(rank, bn::Layout::NHWC)))
        {
            _layout = bn::Layout::NHWC;
        }
        else
        {
            return false;
        }
        return true;
    }

    /// A tensor shaped and laid out as X (Y, dY, dX).
    const data_objects::TensorAttributes* activation(int64_t uid) const
    {
        const auto* tensor = deviceTensor(_context, uid);
        if(tensor == nullptr || !sameDims(*tensor, *_x)
           || !isPackedIn(*tensor, axisOrder(_x->dims()->size(), _layout)))
        {
            return nullptr;
        }
        return tensor;
    }

    /// A per-channel f32 operand: X's rank, dims [1, C, 1, ...], the C values contiguous.
    bool perChannel(int64_t uid) const
    {
        const auto* tensor = deviceTensor(_context, uid);
        if(tensor == nullptr || tensor->data_type() != data_objects::DataType::FLOAT
           || tensor->dims()->size() != _x->dims()->size())
        {
            return false;
        }
        const auto c = _x->dims()->Get(1);
        for(flatbuffers::uoffset_t axis = 0; axis < tensor->dims()->size(); ++axis)
        {
            if(tensor->dims()->Get(axis) != (axis == 1 ? c : 1))
            {
                return false;
            }
        }
        return c == 1 || tensor->strides()->Get(1) == 1;
    }

    /// The problem X describes: (n, c) and the spatial extents folded into (h, w).
    bn::Problem problem(bn::Op op) const
    {
        const auto* dims = _x->dims();
        bn::Problem problem;
        problem.op = op;
        problem.layout = _layout;
        problem.dtype = *dtypeOf(_x->data_type());
        problem.n = dims->Get(0);
        problem.c = dims->Get(1);
        problem.h = 1;
        for(flatbuffers::uoffset_t axis = 2; axis + 1 < dims->size(); ++axis)
        {
            const auto product = bn::checkedProduct(problem.h, dims->Get(axis));
            problem.h = product ? *product : std::numeric_limits<int64_t>::max();
        }
        problem.w = dims->Get(dims->size() - 1);
        return problem;
    }

    const data_objects::TensorAttributes& x() const
    {
        return *_x;
    }

private:
    const MatchContext& _context;
    const data_objects::TensorAttributes* _x = nullptr;
    bn::Layout _layout = bn::Layout::NCHW;
};

/// The output stream dtype: X's, or f32 beside a 16-bit X; nullopt for anything else.
std::optional<bn::OutDtype> outDtypeOf(data_objects::DataType x, data_objects::DataType out)
{
    if(out == x)
    {
        return bn::OutDtype::SAME;
    }
    if(out == data_objects::DataType::FLOAT
       && (x == data_objects::DataType::HALF || x == data_objects::DataType::BFLOAT16))
    {
        return bn::OutDtype::FP32;
    }
    return std::nullopt;
}

bool noPeerStats(const flatbuffers::Vector<int64_t>* peers)
{
    return peers == nullptr || peers->empty();
}

/// Inference: X, mean, variance or inverse std, scale, bias -> Y (and epsilon for the
/// variance form).
template <typename Attributes>
std::optional<MatchedProblem> matchInference(const MatchContext& context,
                                             const Attributes& attributes,
                                             bn::StatForm statForm,
                                             int64_t statUid,
                                             std::optional<int64_t> epsUid)
{
    GraphReader reader(context);
    if(!reader.readX(attributes.x_tensor_uid()))
    {
        return std::nullopt;
    }
    const auto* y = reader.activation(attributes.y_tensor_uid());
    if(y == nullptr || !reader.perChannel(attributes.mean_tensor_uid())
       || !reader.perChannel(statUid) || !reader.perChannel(attributes.scale_tensor_uid())
       || !reader.perChannel(attributes.bias_tensor_uid()))
    {
        return std::nullopt;
    }
    const auto out = outDtypeOf(reader.x().data_type(), y->data_type());
    if(!out || (epsUid && !isScalarOperand(context, *epsUid, true)))
    {
        return std::nullopt;
    }
    MatchedProblem matched{reader.problem(bn::Op::INFER), {}};
    matched.problem.outDtype = *out;
    matched.problem.statForm = statForm;
    matched.problem.running = false;
    matched.problem.saved = false;
    auto& b = matched.binding;
    b[operandSlot("x")] = attributes.x_tensor_uid();
    b[operandSlot("y")] = attributes.y_tensor_uid();
    b[operandSlot("scale")] = attributes.scale_tensor_uid();
    b[operandSlot("bias")] = attributes.bias_tensor_uid();
    b[operandSlot("mean")] = attributes.mean_tensor_uid();
    b[operandSlot(statForm == bn::StatForm::INV_VAR ? "inv_variance" : "variance")] = statUid;
    b[EPS_SLOT] = epsUid;
    return matched;
}

/// Forward training: running statistics all five operands or none; the saved pair both
/// device tensors (requested), both virtual or both absent (not requested).
std::optional<MatchedProblem> matchFwdTrain(const MatchContext& context,
                                            const data_objects::BatchnormAttributes& attributes)
{
    if(!noPeerStats(attributes.peer_stats_tensor_uid()))
    {
        return std::nullopt;
    }
    GraphReader reader(context);
    if(!reader.readX(attributes.x_tensor_uid()))
    {
        return std::nullopt;
    }
    const auto* y = reader.activation(attributes.y_tensor_uid());
    if(y == nullptr || !reader.perChannel(attributes.scale_tensor_uid())
       || !reader.perChannel(attributes.bias_tensor_uid())
       || !isScalarOperand(context, attributes.epsilon_tensor_uid(), true))
    {
        return std::nullopt;
    }
    const auto out = outDtypeOf(reader.x().data_type(), y->data_type());
    if(!out)
    {
        return std::nullopt;
    }
    const std::array<flatbuffers::Optional<int64_t>, 5> running{
        attributes.prev_running_mean_tensor_uid(),
        attributes.prev_running_variance_tensor_uid(),
        attributes.next_running_mean_tensor_uid(),
        attributes.next_running_variance_tensor_uid(),
        attributes.momentum_tensor_uid()};
    const auto present = std::count_if(
        running.begin(), running.end(), [](const auto& uid) { return uid.has_value(); });
    if(present != 0 && present != 5)
    {
        return std::nullopt;
    }
    const bool hasRunning = present == 5;
    if(hasRunning
       && (!reader.perChannel(*running[0]) || !reader.perChannel(*running[1])
           || !reader.perChannel(*running[2]) || !reader.perChannel(*running[3])
           || !isScalarOperand(context, *running[4], false)))
    {
        return std::nullopt;
    }
    const auto mean = attributes.mean_tensor_uid();
    const auto invVariance = attributes.inv_variance_tensor_uid();
    if(mean.has_value() != invVariance.has_value())
    {
        return std::nullopt;
    }
    bool saved = false;
    if(mean.has_value())
    {
        const auto* meanTensor = findTensor(context, *mean);
        const auto* invTensor = findTensor(context, *invVariance);
        if(meanTensor == nullptr || invTensor == nullptr)
        {
            return std::nullopt;
        }
        const bool bothVirtual = meanTensor->virtual_() && invTensor->virtual_();
        if(!bothVirtual)
        {
            if(!reader.perChannel(*mean) || !reader.perChannel(*invVariance))
            {
                return std::nullopt;
            }
            saved = true;
        }
    }
    MatchedProblem matched{reader.problem(bn::Op::FWD_TRAIN), {}};
    matched.problem.outDtype = *out;
    matched.problem.running = hasRunning;
    matched.problem.saved = saved;
    auto& b = matched.binding;
    b[operandSlot("x")] = attributes.x_tensor_uid();
    b[operandSlot("y")] = attributes.y_tensor_uid();
    b[operandSlot("scale")] = attributes.scale_tensor_uid();
    b[operandSlot("bias")] = attributes.bias_tensor_uid();
    b[EPS_SLOT] = attributes.epsilon_tensor_uid();
    if(hasRunning)
    {
        b[operandSlot("running_mean_in")] = running[0];
        b[operandSlot("running_var_in")] = running[1];
        b[operandSlot("running_mean_out")] = running[2];
        b[operandSlot("running_var_out")] = running[3];
        b[MOMENTUM_SLOT] = running[4];
    }
    if(saved)
    {
        b[operandSlot("saved_mean")] = mean;
        b[operandSlot("saved_inv_variance")] = invVariance;
    }
    return matched;
}

/// Backward: dY, X, scale (and the saved mean / inverse std) -> dX, dscale, dbias. Both saved
/// statistics present: the kernels read them; either absent: both are recomputed from X (the
/// node has no epsilon, so the recomputation uses 1e-5). A statistic that is present must be a
/// per-channel device tensor.
std::optional<MatchedProblem> matchBwd(const MatchContext& context,
                                       const data_objects::BatchnormBackwardAttributes& attributes)
{
    if(!noPeerStats(attributes.peer_stats_tensor_uid()))
    {
        return std::nullopt;
    }
    GraphReader reader(context);
    if(!reader.readX(attributes.x_tensor_uid()))
    {
        return std::nullopt;
    }
    const auto* dy = reader.activation(attributes.dy_tensor_uid());
    const auto* dx = reader.activation(attributes.dx_tensor_uid());
    if(dy == nullptr || dx == nullptr || dx->data_type() != reader.x().data_type()
       || !reader.perChannel(attributes.scale_tensor_uid())
       || !reader.perChannel(attributes.dscale_tensor_uid())
       || !reader.perChannel(attributes.dbias_tensor_uid()))
    {
        return std::nullopt;
    }
    const auto out = outDtypeOf(reader.x().data_type(), dy->data_type());
    if(!out)
    {
        return std::nullopt;
    }
    const auto mean = attributes.mean_tensor_uid();
    const auto invVariance = attributes.inv_variance_tensor_uid();
    if((mean.has_value() && !reader.perChannel(*mean))
       || (invVariance.has_value() && !reader.perChannel(*invVariance)))
    {
        return std::nullopt;
    }
    MatchedProblem matched{reader.problem(bn::Op::BWD), {}};
    matched.problem.outDtype = *out;
    matched.problem.running = false;
    matched.problem.saved = mean.has_value() && invVariance.has_value();
    auto& b = matched.binding;
    b[operandSlot("x")] = attributes.x_tensor_uid();
    b[operandSlot("dy")] = attributes.dy_tensor_uid();
    b[operandSlot("scale")] = attributes.scale_tensor_uid();
    b[operandSlot("dx")] = attributes.dx_tensor_uid();
    b[operandSlot("dscale")] = attributes.dscale_tensor_uid();
    b[operandSlot("dbias")] = attributes.dbias_tensor_uid();
    if(matched.problem.saved)
    {
        b[operandSlot("saved_mean")] = mean;
        b[operandSlot("saved_inv_variance")] = invVariance;
    }
    return matched;
}

/// The graph contract: one batchnorm node of @p engine's operation on its architecture (at
/// its wave size), f32 (or unset) compute, a packed channel-first or channel-last X of rank 3
/// to 5 and fp16 / bf16 / fp32, Y / dY of X's dtype or f32 beside a 16-bit X, every
/// per-channel operand f32 of shape [1, C, 1, ...], every bound tensor distinct, and the
/// problem within the adapter's contract (problemRefusal: fewer than 2**31 elements, more than
/// one value per channel for training).
std::optional<MatchedProblem> matchProblem(const Engine& engine, const MatchContext& context)
{
    if(!context.graph.isValid() || context.graph.getGraph().is_override_shape_enabled()
       || !hipdnn_plugin_sdk::archMatches(context.deviceProperties.gcnArchName,
                                          std::string(engine.target.arch),
                                          hipdnn_plugin_sdk::ArchMatchMode::PREFIX)
       || context.deviceProperties.warpSize != engine.target.waveSize
       || context.graph.nodeCount() != 1)
    {
        return std::nullopt;
    }
    const auto& node = context.graph.getNodeWrapper(0);
    const auto compute = node.computeDataType();
    if(node.attributes() == nullptr
       || (compute != data_objects::DataType::FLOAT && compute != data_objects::DataType::UNSET))
    {
        return std::nullopt;
    }
    std::optional<MatchedProblem> matched;
    const auto type = node.attributesType();
    if(engine.op == bn::Op::INFER
       && type == data_objects::NodeAttributes::BatchnormInferenceAttributes)
    {
        const auto& a = node.attributesAs<data_objects::BatchnormInferenceAttributes>();
        matched = matchInference(
            context, a, bn::StatForm::INV_VAR, a.inv_variance_tensor_uid(), std::nullopt);
    }
    else if(engine.op == bn::Op::INFER
            && type == data_objects::NodeAttributes::BatchnormInferenceAttributesVarianceExt)
    {
        const auto& a = node.attributesAs<data_objects::BatchnormInferenceAttributesVarianceExt>();
        matched = matchInference(
            context, a, bn::StatForm::VAR_EPS, a.variance_tensor_uid(), a.epsilon_tensor_uid());
    }
    else if(engine.op == bn::Op::FWD_TRAIN
            && type == data_objects::NodeAttributes::BatchnormAttributes)
    {
        matched = matchFwdTrain(context, node.attributesAs<data_objects::BatchnormAttributes>());
    }
    else if(engine.op == bn::Op::BWD
            && type == data_objects::NodeAttributes::BatchnormBackwardAttributes)
    {
        matched = matchBwd(context, node.attributesAs<data_objects::BatchnormBackwardAttributes>());
    }
    if(!matched)
    {
        return std::nullopt;
    }
    // Every bound tensor distinct: a kernel reads X more than once, so no output may be it.
    std::vector<int64_t> uids;
    for(const auto& uid : matched->binding)
    {
        if(uid)
        {
            uids.push_back(*uid);
        }
    }
    std::sort(uids.begin(), uids.end());
    if(std::adjacent_find(uids.begin(), uids.end()) != uids.end()
       || !bn::problemRefusal(matched->problem).empty())
    {
        return std::nullopt;
    }
    return matched;
}

constexpr size_t PROBLEM_VALUES = 11;

/// The problem token's value: the problem (the golden vectors' ProblemValues order), then the
/// binding as (slot, uid) pairs.
std::vector<int64_t> problemTokenValues(const MatchedProblem& matched)
{
    const auto& p = matched.problem;
    std::vector<int64_t> values{static_cast<int64_t>(p.op),
                                static_cast<int64_t>(p.layout),
                                p.n,
                                p.c,
                                p.h,
                                p.w,
                                static_cast<int64_t>(p.dtype),
                                static_cast<int64_t>(p.outDtype),
                                static_cast<int64_t>(p.statForm),
                                p.running ? 1 : 0,
                                p.saved ? 1 : 0};
    for(size_t slot = 0; slot < matched.binding.size(); ++slot)
    {
        if(matched.binding[slot])
        {
            values.push_back(static_cast<int64_t>(slot));
            values.push_back(*matched.binding[slot]);
        }
    }
    return values;
}

/// The problem graphMatches resolved for @p context, read back from @p bound; matches the
/// graph again when the token is absent or malformed.
std::optional<MatchedProblem>
    matchedFromBound(const Engine& engine, const MatchContext& context, const BoundTokens& bound)
{
    const auto it = bound.find(std::string(engine.problemToken));
    const auto* v = it == bound.end() ? nullptr : std::get_if<std::vector<int64_t>>(&it->second);
    if(v == nullptr || v->size() < PROBLEM_VALUES || (v->size() - PROBLEM_VALUES) % 2 != 0)
    {
        return matchProblem(engine, context);
    }
    MatchedProblem matched;
    auto& p = matched.problem;
    p.op = static_cast<bn::Op>((*v)[0]);
    p.layout = static_cast<bn::Layout>((*v)[1]);
    p.n = (*v)[2];
    p.c = (*v)[3];
    p.h = (*v)[4];
    p.w = (*v)[5];
    p.dtype = static_cast<bn::Dtype>((*v)[6]);
    p.outDtype = static_cast<bn::OutDtype>((*v)[7]);
    p.statForm = static_cast<bn::StatForm>((*v)[8]);
    p.running = (*v)[9] != 0;
    p.saved = (*v)[10] != 0;
    for(size_t i = PROBLEM_VALUES; i < v->size(); i += 2)
    {
        const auto slot = (*v)[i];
        if(slot < 0 || static_cast<size_t>(slot) >= OPERANDS.size())
        {
            return matchProblem(engine, context);
        }
        matched.binding[static_cast<size_t>(slot)] = (*v)[i + 1];
    }
    if(p.op != engine.op)
    {
        return std::nullopt;
    }
    return matched;
}

template <const Engine& E>
std::optional<BoundTokens> graphMatches(const MatchContext& context)
{
    const auto matched = matchProblem(E, context);
    if(!matched)
    {
        return std::nullopt;
    }
    BoundTokens bound{{std::string(E.problemToken), problemTokenValues(*matched)}};
    for(size_t slot = 0; slot < matched->binding.size(); ++slot)
    {
        if(matched->binding[slot])
        {
            bound.emplace(std::string(E.tokenPrefix) + "." + std::string(OPERANDS[slot]) + ".uid",
                          *matched->binding[slot]);
        }
    }
    return bound;
}

/// A kernel's metadata as bn::parseInstance reads it.
struct KernelMetadata
{
    const KernelDefinition& kernel;

    std::optional<int64_t> intField(std::string_view field) const
    {
        const auto it = kernel.metadata.find(std::string(field));
        const auto* value
            = it == kernel.metadata.end() ? nullptr : std::get_if<int64_t>(&it->second);
        return value == nullptr ? std::nullopt : std::optional<int64_t>(*value);
    }

    const std::string* stringField(std::string_view field) const
    {
        const auto it = kernel.metadata.find(std::string(field));
        return it == kernel.metadata.end() ? nullptr : std::get_if<std::string>(&it->second);
    }
};

/// The archive @p kernel's code object is read from, as buildIngestorKernelCode resolves it;
/// empty for a definition built outside a descriptor tree.
std::string archiveOf(const KernelDefinition& kernel)
{
    if(kernel.source.library.empty())
    {
        return {};
    }
    std::error_code ignored;
    const auto origin = std::filesystem::weakly_canonical(kernel.originDirectory, ignored);
    return std::filesystem::weakly_canonical(origin / kernel.source.library, ignored)
        .generic_string();
}

/// The label of a kernel: its code object symbol (the rocKE kernel name).
std::string labelOf(const KernelDefinition& kernel)
{
    return kernel.source.symbol.empty() ? kernel.name : kernel.source.symbol;
}

/// What an engine reads of one kernel: its instance (nullopt for metadata no reviewed launch
/// contract describes, or a kernel that is not prebuilt kpack code).
struct AotPrepared
{
    std::optional<bn::Instance> instance;
};

template <const Engine& E>
AotPrepared decodeAot(const KernelDefinition& kernel)
{
    if(kernel.source.kind != KernelSourceKind::KPACK)
    {
        return {};
    }
    auto instance = bn::parseInstance(KernelMetadata{kernel});
    if(instance && !bn::instanceError(*instance, E.op, E.target).empty())
    {
        instance.reset();
    }
    return AotPrepared{instance};
}

/// Where the kernels of one pack are found: its archive and pack id.
using PackKey = std::pair<std::string, DescriptorId>;

/// Every kernel each engine has loaded, by pack and instance. The kernel prepare hook files
/// each one when the engine's shared state is built, which precedes any match and any
/// dispatch: a plan finds its helpers here, and the score ranks a kernel among its pack's
/// primaries, since no native hook sees the catalog. An instance filed twice with two
/// different kernels is ambiguous and serves nothing.
class PackRegistry
{
public:
    void add(const PackKey& pack, const bn::Instance& instance, const KernelDefinition& kernel)
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        auto& entries = _packs[pack][instance];
        for(auto& entry : entries)
        {
            if(entry.kernelId == kernel.kernelId)
            {
                entry = stripped(kernel);
                return;
            }
        }
        entries.push_back(stripped(kernel));
        _ranks.erase(pack);
    }

    std::optional<KernelDefinition> find(const PackKey& pack, const bn::Instance& instance) const
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        const auto packIt = _packs.find(pack);
        if(packIt == _packs.end())
        {
            return std::nullopt;
        }
        const auto it = packIt->second.find(instance);
        if(it == packIt->second.end() || it->second.size() != 1)
        {
            return std::nullopt;
        }
        return it->second.front();
    }

    /// @p label's position among the labels of @p pack's primaries in ascending order (the
    /// catalog's own order) and their count; nullopt when the pack does not hold it.
    std::optional<std::pair<size_t, size_t>> rank(const PackKey& pack, const std::string& label)
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        auto ranks = _ranks.find(pack);
        if(ranks == _ranks.end())
        {
            std::vector<std::string> labels;
            const auto packIt = _packs.find(pack);
            if(packIt != _packs.end())
            {
                for(const auto& [instance, kernels] : packIt->second)
                {
                    if(instance.helper == 0 && kernels.size() == 1)
                    {
                        labels.push_back(labelOf(kernels.front()));
                    }
                }
            }
            std::sort(labels.begin(), labels.end());
            ranks = _ranks.emplace(pack, std::move(labels)).first;
        }
        const auto& labels = ranks->second;
        const auto it = std::lower_bound(labels.begin(), labels.end(), label);
        if(it == labels.end() || *it != label)
        {
            return std::nullopt;
        }
        return std::make_pair(static_cast<size_t>(it - labels.begin()), labels.size());
    }

private:
    static KernelDefinition stripped(const KernelDefinition& kernel)
    {
        auto copy = kernel;
        copy.prepared = nullptr;
        copy.preparedBy = nullptr;
        return copy;
    }

    mutable std::mutex _mutex;
    std::map<PackKey, std::map<bn::Instance, std::vector<KernelDefinition>>> _packs;
    std::map<PackKey, std::vector<std::string>> _ranks;
};

template <const Engine& E>
PackRegistry& packRegistry()
{
    static PackRegistry s_registry;
    return s_registry;
}

PackKey packOf(const KernelDefinition& kernel)
{
    return {archiveOf(kernel), kernel.packId};
}

/// The KernelPrepareFn registered under the kernel matcher's symbol: the SDK runs it once per
/// kernel when the engine loads, so matching reads AotPrepared instead of the metadata, and it
/// files every kernel for the plans and the score to find. Must not throw.
template <const Engine& E>
std::shared_ptr<const void> aotPrepare(const KernelDefinition& kernel)
{
    try
    {
        auto prepared = std::make_shared<const AotPrepared>(decodeAot<E>(kernel));
        if(prepared->instance)
        {
            packRegistry<E>().add(packOf(kernel), *prepared->instance, kernel);
        }
        return prepared;
    }
    catch(...)
    {
        return nullptr;
    }
}

template <const Engine& E>
const AotPrepared& preparedOf(const KernelDefinition& kernel, AotPrepared& scratch)
{
    if(kernel.preparedBy == &aotPrepare<E> && kernel.prepared != nullptr)
    {
        return *static_cast<const AotPrepared*>(kernel.prepared.get());
    }
    scratch = decodeAot<E>(kernel);
    return scratch;
}

/// The kernel of @p kernel's pack that runs @p instance: @p kernel itself, or a helper.
template <const Engine& E>
std::optional<KernelDefinition> packKernel(const KernelDefinition& kernel,
                                           const bn::Instance& self,
                                           const bn::Instance& instance)
{
    if(instance == self)
    {
        return kernel;
    }
    return packRegistry<E>().find(packOf(kernel), instance);
}

/// The co-resident CTA capacity a test sets for every read-once kernel (0: none).
std::atomic<int64_t>& residentCtasOverride()
{
    static std::atomic<int64_t> s_override{0};
    return s_override;
}

/// The plan of @p kernel on @p matched when it is packaged code of a reviewed launch contract
/// that computes it, every kernel it launches present in its pack. @p capacityOf gives a
/// read-once kernel's capacity.
template <const Engine& E>
std::optional<std::pair<bn::Instance, bn::Plan>> aotKernelInstancePlan(
    const MatchedProblem& matched, const KernelDefinition& kernel, const bn::CapacityOf& capacityOf)
{
    AotPrepared scratch;
    const auto& prepared = preparedOf<E>(kernel, scratch);
    if(!prepared.instance)
    {
        return std::nullopt;
    }
    const auto& self = *prepared.instance;
    const bn::LabelOf labels = [&](const bn::Instance& instance) -> std::optional<std::string> {
        const auto found = packKernel<E>(kernel, self, instance);
        return found ? std::optional<std::string>(labelOf(*found)) : std::nullopt;
    };
    auto result = bn::instancePlan(self, E.op, matched.problem, E.target, labels, capacityOf);
    if(!result.plan)
    {
        return std::nullopt;
    }
    return std::make_pair(self, std::move(*result.plan));
}

template <const Engine& E>
std::optional<bn::Plan> aotKernelPlan(const MatchedProblem& matched,
                                      const KernelDefinition& kernel,
                                      const bn::CapacityOf& capacityOf)
{
    auto planned = aotKernelInstancePlan<E>(matched, kernel, capacityOf);
    if(!planned)
    {
        return std::nullopt;
    }
    return std::move(planned->second);
}

/// The capacity a read-once kernel is matched with: the test override, or the nominal one
/// (the adapter's batchnorm_aot_serves default). The capacity only moves the persistent grid of
/// a plan; the dispatch plans with the loaded kernel's own (dispatchCapacity).
bn::CapacityOf matchCapacity(const bn::Target& target)
{
    return [&target](const bn::Instance&, const std::string&) -> std::optional<int64_t> {
        const auto override = residentCtasOverride().load();
        return override > 0 ? override : target.nominalResidentCtas;
    };
}

template <const Engine& E>
bool aotKernelMatches(const MatchContext& context,
                      const BoundTokens& bound,
                      const KernelDefinition& kernel)
{
    const auto matched = matchedFromBound(E, context, bound);
    return matched && aotKernelPlan<E>(*matched, kernel, matchCapacity(E.target)).has_value();
}

/// Static default order; a trained ranker or BenchmarkPlan replaces it. A serving kernel
/// scores its priority plus the static order model (BatchnormAotOrder.hpp: a boosted-tree
/// prediction of its time over the best instance's, from the problem, the instance and its
/// plan) plus a tie-break by its place in the catalog order (the label order of its pack's
/// primaries: the first scores highest). Only kernels the matcher admitted are scored, so a
/// refusal (and every helper) ranks last.
template <const Engine& E>
double
    aotScore(const MatchContext& context, const BoundTokens& bound, const KernelDefinition& kernel)
{
    const auto matched = matchedFromBound(E, context, bound);
    if(!matched)
    {
        return -1.0;
    }
    const auto planned = aotKernelInstancePlan<E>(*matched, kernel, matchCapacity(E.target));
    if(!planned)
    {
        return -1.0;
    }
    const auto rank = packRegistry<E>().rank(packOf(kernel), labelOf(kernel));
    const double order
        = rank ? 1.0 - static_cast<double>(rank->first) / static_cast<double>(rank->second + 1)
               : 0.0;
    const double model = bn::orderScore(
        E.op, bn::orderFeatures(planned->first, matched->problem, planned->second));
    return static_cast<double>(kernel.priority) + model + bn::ORDER_TIE_WEIGHT * order;
}

std::string engineMessage(const Engine& engine, std::string_view message)
{
    return std::string(engine.name) + " " + std::string(message);
}

void checkHip(hipError_t status, const char* what)
{
    if(status != hipSuccess)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
            std::string("batchnorm AOT ") + what + " failed: " + hipGetErrorString(status));
    }
}

/// The ABI buildIngestorKernelCode verifies a loaded symbol against: every argument of a
/// kernel kind in ABI order, a device pointer or a 4-byte i32 / f32, each at the next offset
/// aligned to its size. NAMES ARE LOAD-BEARING: the rocKE kernels record their parameter
/// names, and the by-value ones cannot be told apart by kind and size alone.
std::vector<KernelArgument> kernelSignature(const bn::Instance& instance)
{
    std::vector<KernelArgument> signature;
    uint32_t offset = 0;
    for(const auto name : bn::argOrder(instance))
    {
        const bool pointer = bn::isPointerArgument(name);
        const uint32_t size = pointer ? sizeof(void*) : sizeof(int32_t);
        offset = (offset + size - 1) / size * size;
        signature.push_back(
            {pointer ? "global_buffer" : "by_value", size, offset, std::string(name)});
        offset += size;
    }
    return signature;
}

IngestorKernelCode loadKernel(const compilation::KpackKernelLoader& loader,
                              const MatchContext& context,
                              const KernelDefinition& kernel,
                              const bn::Step& step)
{
    auto code = buildIngestorKernelCode(loader, context, kernel, kernelSignature(step.instance));
    code.setBlockSize(static_cast<unsigned int>(step.block), 1, 1);
    code.setGridSize(static_cast<unsigned int>(step.grid[0]),
                     static_cast<unsigned int>(step.grid[1]),
                     static_cast<unsigned int>(step.grid[2]));
    // Every kernel of this pack uses statically allocated LDS only.
    code.setSharedMemBytes(0);
    return code;
}

/// Co-resident CTAs of a read-once kernel on the context's device: blocks per CU at its block
/// size (hipModuleOccupancyMaxActiveBlocksPerMultiprocessor on the loaded code object) times
/// the CU count, as rocKE's read-once launcher (resident_ctas) asks. Cached per device and
/// kernel; nullopt when the device or the kernel cannot answer.
class ResidencyCache
{
public:
    std::optional<int64_t> query(const compilation::KpackKernelLoader& loader,
                                 const MatchContext& context,
                                 const KernelDefinition& kernel,
                                 const bn::Instance& instance)
    {
        const int64_t block = instance.family == bn::Family::MCW
                                  ? instance.waves * instance.waveSize
                                  : instance.blockSize;
        const auto key
            = std::make_tuple(context.deviceId, archiveOf(kernel), labelOf(kernel), block);
        {
            const std::lock_guard<std::mutex> lock(_mutex);
            const auto it = _cache.find(key);
            if(it != _cache.end())
            {
                return it->second;
            }
        }
        std::optional<int64_t> capacity;
        try
        {
            // Validates the descriptor's path and signature and loads (or reuses) the module.
            static_cast<void>(
                buildIngestorKernelCode(loader, context, kernel, kernelSignature(instance)));
            std::error_code ignored;
            const auto origin = std::filesystem::weakly_canonical(kernel.originDirectory, ignored);
            const auto archive
                = std::filesystem::weakly_canonical(origin / kernel.source.library, ignored);
            const auto program = loader.load(archive,
                                             kernel.source.tocKey,
                                             context.deviceProperties.gcnArchName,
                                             context.deviceId,
                                             kernel.source.symbol,
                                             kernel.source.sha256,
                                             kernel.name);
            const auto* kpack = dynamic_cast<const compilation::KpackProgram*>(program.get());
            const device::ScopedDevice scope(context.deviceId);
            hipFunction_t function = nullptr;
            int blocks = 0;
            if(kpack != nullptr && scope.bound()
               && hipModuleGetFunction(&function, kpack->module(), kernel.source.symbol.c_str())
                      == hipSuccess
               && hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(
                      &blocks, function, static_cast<int>(block), 0)
                      == hipSuccess
               && blocks > 0 && context.deviceProperties.multiProcessorCount > 0)
            {
                capacity
                    = static_cast<int64_t>(blocks) * context.deviceProperties.multiProcessorCount;
            }
        }
        catch(const std::exception&)
        {
            // No device of the kernel's architecture, or a code object that does not load:
            // no capacity, so the read-once plan is refused (workspaceBytes and prepare alike).
            capacity.reset();
        }
        const std::lock_guard<std::mutex> lock(_mutex);
        _cache[key] = capacity;
        return capacity;
    }

private:
    std::mutex _mutex;
    std::map<std::tuple<int, std::string, std::string, int64_t>, std::optional<int64_t>> _cache;
};

/// One step of a prepared plan: its loaded kernel and the step it runs.
struct PreparedStep
{
    IngestorKernelCode code;
    bn::Step step;
};

class PreparedBatchnorm : public PreparedDispatch
{
public:
    PreparedBatchnorm(Binding binding,
                      std::vector<PreparedStep> steps,
                      std::vector<bn::Region> regions,
                      std::vector<std::string_view> memsets,
                      std::optional<hipdnn_plugin_sdk::ScalarOperand> eps,
                      std::optional<hipdnn_plugin_sdk::ScalarOperand> momentum)
        : _binding(binding)
        , _steps(std::move(steps))
        , _regions(std::move(regions))
        , _memsets(std::move(memsets))
        , _eps(eps)
        , _momentum(momentum)
    {
    }

    const Binding& binding() const
    {
        return _binding;
    }
    const std::vector<PreparedStep>& steps() const
    {
        return _steps;
    }
    const std::vector<bn::Region>& regions() const
    {
        return _regions;
    }
    const std::vector<std::string_view>& memsets() const
    {
        return _memsets;
    }
    const std::optional<hipdnn_plugin_sdk::ScalarOperand>& eps() const
    {
        return _eps;
    }
    const std::optional<hipdnn_plugin_sdk::ScalarOperand>& momentum() const
    {
        return _momentum;
    }

private:
    Binding _binding;
    // Holds every program/module and kernel view; owns no MatchContext data.
    std::vector<PreparedStep> _steps;
    std::vector<bn::Region> _regions;
    std::vector<std::string_view> _memsets;
    std::optional<hipdnn_plugin_sdk::ScalarOperand> _eps;
    std::optional<hipdnn_plugin_sdk::ScalarOperand> _momentum;
};

template <const Engine& E>
class BatchnormDispatchHandler : public IKernelDispatchHandler<Handle>
{
public:
    explicit BatchnormDispatchHandler(const compilation::KpackKernelLoader& loader)
        : _loader(loader)
    {
    }

    /// The plan's workspace: recomputed statistics, split partials, read-once exchange words.
    /// workspaceBytes() and prepare() plan through the same dispatchPlan(), so they refuse the
    /// same graphs and kernels: a kernel without a plan needs none, and prepare() throws.
    size_t workspaceBytes(const MatchContext& context,
                          const BoundTokens& /*bound*/,
                          const KernelDefinition& kernel) const override
    {
        const auto matched = matchProblem(E, context);
        const auto plan = matched ? dispatchPlan(context, *matched, kernel) : std::nullopt;
        return plan ? static_cast<size_t>(plan->workspaceBytes()) : 0;
    }

    std::unique_ptr<PreparedDispatch> prepare(const MatchContext& context,
                                              const BoundTokens& bound,
                                              const KernelDefinition& kernel) const override
    {
        const auto matched = matchProblem(E, context);
        auto plan = matched ? dispatchPlan(context, *matched, kernel) : std::nullopt;
        if(!plan)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                engineMessage(E,
                              "graph or packaged kernel does not satisfy the batchnorm contract"));
        }
        for(size_t slot = 0; slot < OPERANDS.size(); ++slot)
        {
            const auto token
                = std::string(E.tokenPrefix) + "." + std::string(OPERANDS[slot]) + ".uid";
            if(tryGetBoundInt(bound, token) != matched->binding[slot])
            {
                throw hipdnn_plugin_sdk::HipdnnPluginException(
                    HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                    engineMessage(E, "dispatch requires this graph matcher's tensor bindings"));
            }
        }
        AotPrepared scratch;
        const auto& self = *preparedOf<E>(kernel, scratch).instance;
        std::vector<PreparedStep> steps;
        for(auto& step : plan->steps)
        {
            const auto definition = packKernel<E>(kernel, self, step.instance);
            if(!definition)
            {
                throw hipdnn_plugin_sdk::HipdnnPluginException(
                    HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                    engineMessage(E, std::string(bn::REASON_MISSING_HELPER)));
            }
            auto code = loadKernel(_loader, context, *definition, step);
            steps.push_back({std::move(code), std::move(step)});
        }
        const auto& tensors = context.graph.getTensorMap();
        std::optional<hipdnn_plugin_sdk::ScalarOperand> eps;
        std::optional<hipdnn_plugin_sdk::ScalarOperand> momentum;
        if(matched->binding[EPS_SLOT])
        {
            eps = hipdnn_plugin_sdk::makeScalarOperand(
                tensors, *matched->binding[EPS_SLOT], "epsilon");
        }
        if(matched->binding[MOMENTUM_SLOT])
        {
            momentum = hipdnn_plugin_sdk::makeScalarOperand(
                tensors, *matched->binding[MOMENTUM_SLOT], "momentum");
        }
        return std::make_unique<PreparedBatchnorm>(
            matched->binding, std::move(steps), plan->regions, plan->memsets, eps, momentum);
    }

    void launch(const Handle& handle,
                const PreparedDispatch& prepared,
                const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                uint32_t numDeviceBuffers,
                void* workspace) const override
    {
        const auto& bnPrepared = dynamic_cast<const PreparedBatchnorm&>(prepared);
        if(deviceBuffers == nullptr)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM, engineMessage(E, "requires device buffers"));
        }
        const auto& binding = bnPrepared.binding();
        // Every bound tensor's device pointer, non-null and 16-byte aligned (the kernels' vector
        // accesses); the scalars are host values.
        std::array<void*, OPERANDS.size()> pointers{};
        for(size_t slot = 0; slot < EPS_SLOT; ++slot)
        {
            if(!binding[slot])
            {
                continue;
            }
            void* ptr = hipdnn_plugin_sdk::findDeviceBuffer(
                            *binding[slot], deviceBuffers, numDeviceBuffers)
                            .ptr;
            if(ptr == nullptr || reinterpret_cast<uintptr_t>(ptr) % 16 != 0)
            {
                throw hipdnn_plugin_sdk::HipdnnPluginException(
                    HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                    engineMessage(E, "requires non-null device pointers aligned to 16 bytes"));
            }
            pointers[slot] = ptr;
        }
        const auto scalar = [&](const std::optional<hipdnn_plugin_sdk::ScalarOperand>& operand,
                                bool nonNegative,
                                const char* what) -> float {
            if(!operand)
            {
                throw hipdnn_plugin_sdk::HipdnnPluginException(
                    HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                    engineMessage(E, std::string("plan reads an unbound ") + what));
            }
            const auto value = hipdnn_plugin_sdk::toDouble(
                hipdnn_plugin_sdk::resolveScalarOperand(*operand, deviceBuffers, numDeviceBuffers));
            if(!isUsableScalar(value, nonNegative))
            {
                throw hipdnn_plugin_sdk::HipdnnPluginException(
                    HIPDNN_PLUGIN_STATUS_INVALID_VALUE,
                    engineMessage(E,
                                  std::string("needs a finite f32 ") + what
                                      + "; this execution "
                                        "supplied "
                                      + std::to_string(value)));
            }
            return static_cast<float>(value);
        };
        const auto& regions = bnPrepared.regions();
        if(!regions.empty()
           && (workspace == nullptr || reinterpret_cast<uintptr_t>(workspace) % 16 != 0))
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                engineMessage(E, "requires a workspace aligned to 16 bytes"));
        }
        const auto region = [&](std::string_view name) -> std::pair<char*, int64_t> {
            for(const auto& entry : regions)
            {
                if(entry.name == name)
                {
                    return {static_cast<char*>(workspace) + entry.offset, entry.bytes};
                }
            }
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                engineMessage(E, "plan binds a workspace region it does not lay out"));
        };
        // Everything below goes on the launch stream, so the plan stays stream-ordered.
        const auto stream = handle.getStream();
        // Every runtime scalar a step reads is resolved and checked before anything is enqueued,
        // so a refused value launches nothing.
        std::optional<float> epsilon;
        std::optional<float> momentum;
        for(const auto& preparedStep : bnPrepared.steps())
        {
            for(const auto& arg : preparedStep.step.args)
            {
                if(arg.kind != bn::ArgKind::SCALAR)
                {
                    continue;
                }
                if(arg.ref == "eps")
                {
                    if(!epsilon)
                    {
                        epsilon = scalar(bnPrepared.eps(), true, "epsilon");
                    }
                }
                else if(!momentum)
                {
                    momentum = scalar(bnPrepared.momentum(), false, "momentum");
                }
            }
        }
        // Exchange regions that are adjacent in the workspace are zeroed by one fill.
        const auto spans = bn::memsetSpans(regions, bnPrepared.memsets());
        if(!spans)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                engineMessage(E, "plan zeroes a workspace region it does not lay out"));
        }
        for(const auto& [offset, bytes] : *spans)
        {
            checkHip(
                hipMemsetAsync(
                    static_cast<char*>(workspace) + offset, 0, static_cast<size_t>(bytes), stream),
                "read-once exchange zero-fill");
        }
        for(const auto& [code, step] : bnPrepared.steps())
        {
            // One 8-byte slot per argument, holding a pointer, an i32 or an f32.
            std::vector<std::array<unsigned char, 8>> storage(step.args.size());
            std::vector<void*> params(step.args.size());
            for(size_t i = 0; i < step.args.size(); ++i)
            {
                const auto& arg = step.args[i];
                auto* slot = storage[i].data();
                switch(arg.kind)
                {
                case bn::ArgKind::BUF:
                {
                    void* ptr = pointers[operandSlot(arg.ref)];
                    std::memcpy(slot, static_cast<const void*>(&ptr), sizeof(ptr));
                    break;
                }
                case bn::ArgKind::NUL:
                {
                    void* ptr = nullptr;
                    std::memcpy(slot, static_cast<const void*>(&ptr), sizeof(ptr));
                    break;
                }
                case bn::ArgKind::WS:
                {
                    void* ptr = region(arg.ref).first;
                    std::memcpy(slot, static_cast<const void*>(&ptr), sizeof(ptr));
                    break;
                }
                case bn::ArgKind::INT:
                {
                    const auto value = static_cast<int32_t>(arg.integer);
                    std::memcpy(slot, &value, sizeof(value));
                    break;
                }
                case bn::ArgKind::SCALAR:
                {
                    const float value = arg.ref == "eps" ? *epsilon : *momentum;
                    std::memcpy(slot, &value, sizeof(value));
                    break;
                }
                case bn::ArgKind::FLOAT:
                default:
                    std::memcpy(slot, &arg.real, sizeof(arg.real));
                    break;
                }
                params[i] = slot;
            }
            code.kernelForStream(stream).launchWithParams(stream, params.data());
        }
    }

private:
    /// The plan the dispatch runs: the read-once capacity is the loaded kernel's own occupancy
    /// (or the test override), each read-once kernel (and the statistics twin) asked for its own.
    std::optional<bn::Plan> dispatchPlan(const MatchContext& context,
                                         const MatchedProblem& matched,
                                         const KernelDefinition& kernel) const
    {
        AotPrepared scratch;
        const auto& prepared = preparedOf<E>(kernel, scratch);
        if(!prepared.instance)
        {
            return std::nullopt;
        }
        const auto self = *prepared.instance;
        const bn::CapacityOf capacity
            = [&](const bn::Instance& instance, const std::string&) -> std::optional<int64_t> {
            const auto override = residentCtasOverride().load();
            if(override > 0)
            {
                return override;
            }
            const auto definition = packKernel<E>(kernel, self, instance);
            if(!definition)
            {
                return std::nullopt;
            }
            return _residency.query(_loader, context, *definition, instance);
        };
        return aotKernelPlan<E>(matched, kernel, capacity);
    }

    const compilation::KpackKernelLoader& _loader;
    mutable ResidencyCache _residency;
};

template <const Engine& E>
const BatchnormDispatchHandler<E>& dispatchHandler()
{
    // The registries retain non-owning pointers; both dependencies live for the process,
    // including across provider handle destruction and recreation.
    static const compilation::KpackKernelLoader s_loader(E.moduleCache());
    static const BatchnormDispatchHandler<E> s_handler(s_loader);
    return s_handler;
}

template <const Engine& E>
void registerSymbols(SymbolScope<Handle>& scope)
{
    // No CandidateFilterFn: the catalog is small, so every serving instance is a candidate and
    // the ranker chooses.
    scope.add(std::string(E.graphMatcherSymbol), &graphMatches<E>);
    scope.add(std::string(E.kernelMatcherSymbol), &aotKernelMatches<E>);
    scope.add(std::string(E.kernelMatcherSymbol), &aotPrepare<E>);
    scope.add(std::string(E.scoreSymbol), &aotScore<E>);
    scope.add(std::string(E.dispatchSymbol), &dispatchHandler<E>());
}

} // namespace

compilation::KpackModuleCache& gfx950BatchnormInferAotKpackModuleCache()
{
    static compilation::KpackModuleCache s_moduleCache;
    return s_moduleCache;
}

compilation::KpackModuleCache& gfx950BatchnormFwdTrainAotKpackModuleCache()
{
    static compilation::KpackModuleCache s_moduleCache;
    return s_moduleCache;
}

compilation::KpackModuleCache& gfx950BatchnormBwdAotKpackModuleCache()
{
    static compilation::KpackModuleCache s_moduleCache;
    return s_moduleCache;
}

void registerGfx950BatchnormInferAotSymbols(SymbolScope<Handle>& scope)
{
    registerSymbols<GFX950_INFER_ENGINE>(scope);
}

void registerGfx950BatchnormFwdTrainAotSymbols(SymbolScope<Handle>& scope)
{
    registerSymbols<GFX950_FWD_TRAIN_ENGINE>(scope);
}

void registerGfx950BatchnormBwdAotSymbols(SymbolScope<Handle>& scope)
{
    registerSymbols<GFX950_BWD_ENGINE>(scope);
}

void resetGfx950BatchnormInferAotModuleCache()
{
    gfx950BatchnormInferAotKpackModuleCache().clear();
}

void resetGfx950BatchnormFwdTrainAotModuleCache()
{
    gfx950BatchnormFwdTrainAotKpackModuleCache().clear();
}

void resetGfx950BatchnormBwdAotModuleCache()
{
    gfx950BatchnormBwdAotKpackModuleCache().clear();
}

void setBatchnormAotResidentCtasForTesting(int64_t ctas)
{
    residentCtasOverride().store(ctas);
}

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
