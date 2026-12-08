// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
//
// The four forwarded convolution entry points share one shape: read the MIOpen
// descriptors through the public _impl getters, decline the combinations hipDNN
// cannot express, then hand the problem to RunCachedGraph with the function that
// builds its graph.

#include "hipdnn_conv.hpp"
#include "hipdnn_graph.hpp"
#include "hipdnn_tensor.hpp"
#include "hipdnn_types.hpp"

#include "miopen_impl.h"

#include <hipdnn_frontend.hpp>

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace miopen {
namespace wrapper {
namespace hipdnn {

namespace {

namespace fe = hipdnn_frontend;

// Any distinct values would do; hipDNN only needs them to match between the
// tensor attributes and the variant pack.
constexpr int64_t kUidA    = 1; // x for fprop, dy for dgrad and wgrad
constexpr int64_t kUidB    = 2; // w for fprop and dgrad, x for wgrad
constexpr int64_t kUidOut  = 3;
constexpr int64_t kUidBias = 4;

struct ConvInfo
{
    std::vector<int64_t> pads;
    std::vector<int64_t> strides;
    std::vector<int64_t> dilations;
    miopenConvolutionMode_t mode{};
    int groupCount      = 1;
    int fp16AltImpl     = -1;
    int deterministic   = 0;
    int fp8RoundingMode = miopenF8RoundingModeStochastic;
};

// Tensors in node order: the two convolution inputs, the result, then the bias
// for the fused kind.
struct ConvProblem
{
    GraphKind kind = GraphKind::ConvFprop;
    std::vector<TensorInfo> tensors;
    ConvInfo conv;
    miopenActivationMode_t act = miopenActivationPASTHRU;
};

miopenStatus_t ReadConvolution(miopenConvolutionDescriptor_t desc, ConvInfo& out)
{
    int spatialDim = 0;
    if(miopenGetConvolutionSpatialDim_impl(desc, &spatialDim) != miopenStatusSuccess ||
       spatialDim <= 0)
        return miopenStatusInvalidValue;

    std::vector<int> pads(static_cast<size_t>(spatialDim));
    std::vector<int> strides(static_cast<size_t>(spatialDim));
    std::vector<int> dilations(static_cast<size_t>(spatialDim));
    int returnedSpatialDim = 0;
    miopenConvolutionMode_t mode{};
    if(miopenGetConvolutionNdDescriptor_impl(desc,
                                             spatialDim,
                                             &returnedSpatialDim,
                                             pads.data(),
                                             strides.data(),
                                             dilations.data(),
                                             &mode) != miopenStatusSuccess)
        return miopenStatusInvalidValue;

    int groupCount = 1;
    if(miopenGetConvolutionGroupCount_impl(desc, &groupCount) != miopenStatusSuccess)
        return miopenStatusInvalidValue;

    const auto readAttribute = [desc](miopenConvolutionAttrib_t attribute, int& value) {
        return miopenGetConvolutionAttribute_impl(desc, attribute, &value) == miopenStatusSuccess;
    };
    if(!readAttribute(MIOPEN_CONVOLUTION_ATTRIB_FP16_ALT_IMPL, out.fp16AltImpl) ||
       !readAttribute(MIOPEN_CONVOLUTION_ATTRIB_DETERMINISTIC, out.deterministic) ||
       !readAttribute(MIOPEN_CONVOLUTION_ATTRIB_FP8_ROUNDING_MODE, out.fp8RoundingMode))
        return miopenStatusInvalidValue;

    out.pads.assign(pads.begin(), pads.end());
    out.strides.assign(strides.begin(), strides.end());
    out.dilations.assign(dilations.begin(), dilations.end());
    out.mode       = mode;
    out.groupCount = groupCount;
    return miopenStatusSuccess;
}

// MIOpen itself serves only 2-D and 3-D convolutions.
constexpr size_t kMinSpatialDims = 2;
constexpr size_t kMaxSpatialDims = 3;

// hipDNN derives the group count as x channels / weight channels, so a mismatch would run with a
// different count than the caller set. MIOpen checks the channel counts only for NCHW and its
// vectorized layouts, not for NHWC or the 3-D layouts. The channel is dimension 1 in every
// layout. `x` and `w` are the convolution's input and weight in every direction.
const char* CheckGroupCount(const ConvProblem& problem)
{
    const TensorInfo* x = nullptr;
    const TensorInfo* w = nullptr;
    switch(problem.kind)
    {
    case GraphKind::ConvFprop:
    case GraphKind::ConvBiasActivation:
        x = &problem.tensors[0];
        w = &problem.tensors[1];
        break;
    case GraphKind::ConvDgrad:
        x = &problem.tensors[2];
        w = &problem.tensors[1];
        break;
    case GraphKind::ConvWgrad:
        x = &problem.tensors[1];
        w = &problem.tensors[2];
        break;
    case GraphKind::BnFwdTraining:
    case GraphKind::BnFwdInference:
    case GraphKind::BnFwdInferenceInvVar:
    case GraphKind::BnBackward:
    case GraphKind::BnBackwardActivation: break;
    }
    if(x == nullptr || x->dims.size() < 2 || w->dims.size() < 2)
        return "tensors need at least a batch and a channel dimension";
    const int64_t groups = problem.conv.groupCount;
    if(groups < 1)
        return "the group count must be at least 1";
    if(x->dims[1] != groups * w->dims[1] || w->dims[0] % groups != 0)
        return "the channel counts do not fit the group count: one data tensor needs the group "
               "count times the weight's second dimension as its channels, and the weight's first "
               "dimension must divide by the group count";
    return nullptr;
}

// Returns why hipDNN cannot take this problem, or null when it can.
const char* CheckSupported(const ConvProblem& problem)
{
    const std::vector<TensorInfo>& tensors = problem.tensors;
    const ConvInfo& conv                   = problem.conv;
    fe::DataType unused{};
    if(!ComputeTypeFor(tensors.front().dataType, unused))
        return "this data type has no hipDNN convolution";
    for(const TensorInfo& tensor : tensors)
    {
        if(!ToHipdnnDataType(tensor.dataType, unused))
            return "this data type has no hipDNN convolution";
    }
    if(const char* reason = CheckTensorLayouts(tensors))
        return reason;
    for(const TensorInfo& tensor : tensors)
    {
        // A hipDNN graph cannot convert a tensor, so forwarding would compute in the data type.
        if(tensor.hasCastType)
            return "a tensor cast type (miopenSetTensorCastType) is not forwarded to hipDNN";
    }
    if(conv.pads.size() < kMinSpatialDims || conv.pads.size() > kMaxSpatialDims)
        return "only 2-D and 3-D convolutions are forwarded to hipDNN";
    if(const char* reason = CheckGroupCount(problem))
        return reason;
    // hipDNN has no setting for these, so a forwarded call would ignore them. Any
    // non-default value is declined: whether it changes the result depends on the
    // data type and device, and copying MIOpen's rules for that here would drift.
    if(conv.deterministic != 0)
        return "a non-default MIOPEN_CONVOLUTION_ATTRIB_DETERMINISTIC is not forwarded to hipDNN";
    if(conv.fp16AltImpl != -1)
        return "a non-default MIOPEN_CONVOLUTION_ATTRIB_FP16_ALT_IMPL is not forwarded to hipDNN";
    if(conv.fp8RoundingMode != miopenF8RoundingModeStochastic)
        return "a non-default MIOPEN_CONVOLUTION_ATTRIB_FP8_ROUNDING_MODE is not forwarded to "
               "hipDNN";
    // MATH_TYPE is not checked: its non-default value only allows TF32, so the
    // full-precision result the default asks for satisfies both values. The
    // graph never uses TF32, though, so a caller who allows it gets no speed-up.
    return nullptr;
}

PlanKey MakePlanKey(miopenHandle_t handle, const ConvProblem& problem)
{
    PlanKey key;
    key.handle = handle;

    std::vector<int64_t>& out = key.problem;
    out.push_back(static_cast<int64_t>(problem.kind));
    out.push_back(static_cast<int64_t>(problem.act));
    out.push_back(static_cast<int64_t>(problem.tensors.size()));
    for(const TensorInfo& tensor : problem.tensors)
        AppendTensor(out, tensor);
    AppendList(out, problem.conv.pads);
    AppendList(out, problem.conv.strides);
    AppendList(out, problem.conv.dilations);
    out.push_back(static_cast<int64_t>(problem.conv.mode));
    out.push_back(problem.conv.groupCount);
    return key;
}

// Builds the graph for one problem. `a` and `b` are the two convolution inputs
// in node order, `out` is the node's result; bias is present only for the fused
// kind.
bool PopulateGraph(const ConvProblem& problem, fe::graph::Graph& graph)
{
    // Each tensor keeps its own type: MIOpen accepts mixed-type problems such as
    // int8 x and w with an int32 or float y.
    std::vector<fe::DataType> types(problem.tensors.size());
    for(size_t i = 0; i < problem.tensors.size(); ++i)
    {
        if(!ToHipdnnDataType(problem.tensors[i].dataType, types[i]))
            return false;
    }
    fe::DataType computeType{};
    if(!ComputeTypeFor(problem.tensors.front().dataType, computeType))
        return false;

    // Without the intermediate type, the virtual tensors between the fused
    // graph's nodes are left with no data type at all and the build fails.
    graph.set_io_data_type(types.front())
        .set_compute_data_type(computeType)
        .set_intermediate_data_type(computeType);

    auto a                    = MakeTensor(problem.tensors[0], types[0], kUidA);
    auto b                    = MakeTensor(problem.tensors[1], types[1], kUidB);
    const TensorInfo& outInfo = problem.tensors[2];

    std::shared_ptr<fe::graph::TensorAttributes> out;
    switch(problem.kind)
    {
    case GraphKind::ConvFprop:
    case GraphKind::ConvBiasActivation: {
        fe::graph::ConvFpropAttributes conv;
        conv.set_padding(problem.conv.pads)
            .set_stride(problem.conv.strides)
            .set_dilation(problem.conv.dilations);
        out = graph.conv_fprop(a, b, conv);
        break;
    }
    case GraphKind::ConvDgrad: {
        // MIOpen's padding is symmetric -- one array -- so pre and post both get
        // the same values.
        fe::graph::ConvDgradAttributes conv;
        conv.set_pre_padding(problem.conv.pads)
            .set_post_padding(problem.conv.pads)
            .set_stride(problem.conv.strides)
            .set_dilation(problem.conv.dilations);
        out = graph.conv_dgrad(a, b, conv);
        break;
    }
    case GraphKind::ConvWgrad: {
        fe::graph::ConvWgradAttributes conv;
        conv.set_pre_padding(problem.conv.pads)
            .set_post_padding(problem.conv.pads)
            .set_stride(problem.conv.strides)
            .set_dilation(problem.conv.dilations);
        out = graph.conv_wgrad(a, b, conv);
        break;
    }
    case GraphKind::BnFwdTraining:
    case GraphKind::BnFwdInference:
    case GraphKind::BnFwdInferenceInvVar:
    case GraphKind::BnBackward:
    case GraphKind::BnBackwardActivation: break;
    }

    if(out == nullptr)
        return false;

    if(problem.kind == GraphKind::ConvBiasActivation)
    {
        // The convolution result is an intermediate now, so it needs the shape
        // the bias add will broadcast against.
        out->set_dim(outInfo.dims).set_stride(outInfo.strides);

        auto bias = MakeTensor(problem.tensors[3], types[3], kUidBias);

        // The MIOpen provider requires the bias add to compute in the bias type
        // and the activation in FLOAT.
        fe::graph::PointwiseAttributes add;
        add.set_mode(fe::PointwiseMode::ADD).set_compute_data_type(types[3]);
        out = graph.pointwise(out, bias, add);

        fe::PointwiseMode activation{};
        if(!ToPointwiseActivation(problem.act, activation))
            return false;
        out->set_dim(outInfo.dims).set_stride(outInfo.strides);

        fe::graph::PointwiseAttributes activationAttributes;
        activationAttributes.set_mode(activation).set_compute_data_type(computeType);
        out = graph.pointwise(out, activationAttributes);
    }

    return MarkOutput(out, outInfo, types[2], kUidOut);
}

miopenStatus_t RunProblem(miopenHandle_t handle,
                          const ConvProblem& problem,
                          VariantPack& variantPack,
                          void* workspace,
                          size_t workspaceSize)
{
    return RunCachedGraph(
        handle,
        MakePlanKey(handle, problem),
        [&problem](fe::graph::Graph& graph) { return PopulateGraph(problem, graph); },
        variantPack,
        workspace,
        workspaceSize);
}

// MIOpen runs a transposed convolution as the ordinary one in the opposite direction, and
// transposed backward weights as ordinary backward weights with x and dy swapped (see
// convolution_api.cpp). Output padding needs nothing: hipDNN's shape rule rounds down by the
// stride. Resetting the mode lets both forms share one cached plan.
// Returns true when the two inputs were swapped, so the caller swaps their data too.
bool ToOrdinaryRoles(ConvProblem& problem)
{
    if(problem.conv.mode != miopenTranspose)
        return false;
    problem.conv.mode = miopenConvolution;
    switch(problem.kind)
    {
    case GraphKind::ConvFprop: problem.kind = GraphKind::ConvDgrad; return false;
    case GraphKind::ConvDgrad: problem.kind = GraphKind::ConvFprop; return false;
    case GraphKind::ConvWgrad: std::swap(problem.tensors[0], problem.tensors[1]); return true;
    case GraphKind::ConvBiasActivation: break;
    case GraphKind::BnFwdTraining:
    case GraphKind::BnFwdInference:
    case GraphKind::BnFwdInferenceInvVar:
    case GraphKind::BnBackward:
    case GraphKind::BnBackwardActivation: break;
    }
    return false;
}

// Shared tail of the three plain convolution entry points. `a`, `b` and `out`
// are the node's inputs and result in node order.
miopenStatus_t ForwardConvolution(miopenHandle_t handle,
                                  GraphKind kind,
                                  const void* alpha,
                                  const void* beta,
                                  miopenTensorDescriptor_t aDesc,
                                  const void* aData,
                                  miopenTensorDescriptor_t bDesc,
                                  const void* bData,
                                  miopenConvolutionDescriptor_t convDesc,
                                  miopenTensorDescriptor_t outDesc,
                                  void* outData,
                                  void* workspace,
                                  size_t workspaceSize)
{
    if(!IsAvailable())
        return RecordFailure(miopenStatusInternalError, "hipDNN forwarding is unavailable");

    ConvProblem problem;
    problem.kind = kind;
    problem.tensors.resize(3);
    if(ReadTensor(aDesc, problem.tensors[0]) != miopenStatusSuccess ||
       ReadTensor(bDesc, problem.tensors[1]) != miopenStatusSuccess ||
       ReadTensor(outDesc, problem.tensors[2]) != miopenStatusSuccess ||
       ReadConvolution(convDesc, problem.conv) != miopenStatusSuccess)
        return RecordFailure(miopenStatusBadParm, "could not read the MIOpen descriptors");

    if(ToOrdinaryRoles(problem))
        std::swap(aData, bData);

    // MIOpen reads alpha and beta as the output tensor's type. Its own 2-D
    // convolution returns the same status.
    const miopenDataType_t scalarType = problem.tensors[2].dataType;
    if(!ScalarEquals(alpha, scalarType, 1.0) || !ScalarEquals(beta, scalarType, 0.0))
        return RecordFailure(miopenStatusNotImplemented,
                             "hipDNN convolution supports only alpha=1, beta=0");

    if(const char* reason = CheckSupported(problem))
        return RecordFailure(miopenStatusUnsupportedOp, reason);

    VariantPack variantPack{
        {kUidA, const_cast<void*>(aData)},
        {kUidB, const_cast<void*>(bData)},
        {kUidOut, outData},
    };
    return RunProblem(handle, problem, variantPack, workspace, workspaceSize);
}

} // namespace

miopenStatus_t ConvolutionForward(miopenHandle_t handle,
                                  const void* alpha,
                                  const miopenTensorDescriptor_t xDesc,
                                  const void* x,
                                  const miopenTensorDescriptor_t wDesc,
                                  const void* w,
                                  const miopenConvolutionDescriptor_t convDesc,
                                  miopenConvFwdAlgorithm_t /*algo*/,
                                  const void* beta,
                                  const miopenTensorDescriptor_t yDesc,
                                  void* y,
                                  void* workSpace,
                                  size_t workSpaceSize)
{
    return ForwardConvolution(handle,
                              GraphKind::ConvFprop,
                              alpha,
                              beta,
                              xDesc,
                              x,
                              wDesc,
                              w,
                              convDesc,
                              yDesc,
                              y,
                              workSpace,
                              workSpaceSize);
}

miopenStatus_t ConvolutionBackwardData(miopenHandle_t handle,
                                       const void* alpha,
                                       const miopenTensorDescriptor_t dyDesc,
                                       const void* dy,
                                       const miopenTensorDescriptor_t wDesc,
                                       const void* w,
                                       const miopenConvolutionDescriptor_t convDesc,
                                       miopenConvBwdDataAlgorithm_t /*algo*/,
                                       const void* beta,
                                       const miopenTensorDescriptor_t dxDesc,
                                       void* dx,
                                       void* workSpace,
                                       size_t workSpaceSize)
{
    return ForwardConvolution(handle,
                              GraphKind::ConvDgrad,
                              alpha,
                              beta,
                              dyDesc,
                              dy,
                              wDesc,
                              w,
                              convDesc,
                              dxDesc,
                              dx,
                              workSpace,
                              workSpaceSize);
}

miopenStatus_t ConvolutionBackwardWeights(miopenHandle_t handle,
                                          const void* alpha,
                                          const miopenTensorDescriptor_t dyDesc,
                                          const void* dy,
                                          const miopenTensorDescriptor_t xDesc,
                                          const void* x,
                                          const miopenConvolutionDescriptor_t convDesc,
                                          miopenConvBwdWeightsAlgorithm_t /*algo*/,
                                          const void* beta,
                                          const miopenTensorDescriptor_t dwDesc,
                                          void* dw,
                                          void* workSpace,
                                          size_t workSpaceSize)
{
    return ForwardConvolution(handle,
                              GraphKind::ConvWgrad,
                              alpha,
                              beta,
                              dyDesc,
                              dy,
                              xDesc,
                              x,
                              convDesc,
                              dwDesc,
                              dw,
                              workSpace,
                              workSpaceSize);
}

miopenStatus_t ConvolutionBiasActivationForward(miopenHandle_t handle,
                                                const void* alpha1,
                                                const miopenTensorDescriptor_t xDesc,
                                                const void* x,
                                                const miopenTensorDescriptor_t wDesc,
                                                const void* w,
                                                const miopenConvolutionDescriptor_t convDesc,
                                                miopenConvFwdAlgorithm_t /*algo*/,
                                                void* workspace,
                                                size_t workspaceSizeInBytes,
                                                const void* alpha2,
                                                const miopenTensorDescriptor_t /*zDesc*/,
                                                const void* /*z*/,
                                                const miopenTensorDescriptor_t biasDesc,
                                                const void* bias,
                                                const miopenActivationDescriptor_t activationDesc,
                                                const miopenTensorDescriptor_t yDesc,
                                                void* y)
{
    if(!IsAvailable())
        return RecordFailure(miopenStatusInternalError, "hipDNN forwarding is unavailable");

    ConvProblem problem;
    problem.kind = GraphKind::ConvBiasActivation;
    problem.tensors.resize(4);
    if(ReadTensor(xDesc, problem.tensors[0]) != miopenStatusSuccess ||
       ReadTensor(wDesc, problem.tensors[1]) != miopenStatusSuccess ||
       ReadTensor(yDesc, problem.tensors[2]) != miopenStatusSuccess ||
       ReadTensor(biasDesc, problem.tensors[3]) != miopenStatusSuccess ||
       ReadConvolution(convDesc, problem.conv) != miopenStatusSuccess)
        return RecordFailure(miopenStatusBadParm, "could not read the MIOpen descriptors");

    // MIOpen reads alpha1 and alpha2 as float for every tensor type, and a null
    // one as 1. alpha2 scales z, which the graph lacks, so only alpha2 = 0 can be
    // forwarded.
    if(alpha1 != nullptr && !ScalarEquals(alpha1, miopenFloat, 1.0))
        return RecordFailure(miopenStatusUnsupportedOp,
                             "hipDNN fused convolution supports only alpha1=1");
    if(alpha2 == nullptr)
        return RecordFailure(miopenStatusUnsupportedOp,
                             "alpha2 is null, which MIOpen reads as 1, and hipDNN fused "
                             "convolution does not support adding z");
    if(!ScalarEquals(alpha2, miopenFloat, 0.0))
        return RecordFailure(miopenStatusUnsupportedOp,
                             "hipDNN fused convolution supports only alpha2=0");

    // The fused graph is a forward convolution.
    if(problem.conv.mode == miopenTranspose)
        return RecordFailure(miopenStatusUnsupportedOp,
                             "a transposed fused convolution is not forwarded to hipDNN");

    // MIOpen's fused direct kernel ignores the group count, and the other fused solvers decline
    // groups, so no fused solver computes a grouped convolution correctly.
    if(problem.conv.groupCount != 1)
        return RecordFailure(miopenStatusUnsupportedOp,
                             "a grouped fused convolution is not forwarded to hipDNN");

    if(const char* reason = CheckSupported(problem))
        return RecordFailure(miopenStatusUnsupportedOp, reason);

    if(ReadActivationMode(activationDesc, problem.act) != miopenStatusSuccess)
        return RecordFailure(miopenStatusBadParm, "could not read the activation descriptor");

    // Matches the status MIOpen's own fused path returns.
    if(problem.act != miopenActivationRELU)
        return RecordFailure(miopenStatusNotImplemented,
                             "only Activation Mode == miopenActivationRELU is supported");

    VariantPack variantPack{
        {kUidA, const_cast<void*>(x)},
        {kUidB, const_cast<void*>(w)},
        {kUidBias, const_cast<void*>(bias)},
        {kUidOut, y},
    };
    return RunProblem(handle, problem, variantPack, workspace, workspaceSizeInBytes);
}

} // namespace hipdnn
} // namespace wrapper
} // namespace miopen
