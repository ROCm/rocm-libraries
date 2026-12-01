// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
//
// The two forwarded pooling entry points, forward and backward. Each reads the
// MIOpen descriptors through the public _impl getters, fails the calls MIOpen
// itself rejects with MIOpen's status and in MIOpen's order, declines the
// combinations hipDNN cannot express, then hands the problem to RunCachedGraph
// with the function that builds its graph.
//
// The max-pool index never passes through scratch: the caller's workspace is
// bound as the graph's index tensor, so hipDNN writes (and reads) the index at
// the width the caller chose. See hipdnn_pooling.hpp for what that allows.

#include "hipdnn_pooling.hpp"
#include "hipdnn_graph.hpp"
#include "hipdnn_tensor.hpp"
#include "hipdnn_types.hpp"

#include "miopen_impl.h"

#include <hipdnn_frontend.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <utility>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace miopen {
namespace wrapper {
namespace hipdnn {

namespace {

namespace fe = hipdnn_frontend;

// Any distinct values would do; hipDNN only needs them to match between the
// tensor attributes and the variant pack.
constexpr int64_t kUidX     = 1;
constexpr int64_t kUidY     = 2;
constexpr int64_t kUidIndex = 3;
constexpr int64_t kUidDy    = 4;
constexpr int64_t kUidDx    = 5;

// Positions in PoolProblem::tensors. Forward holds x and y, backward all four.
constexpr size_t kIdxX  = 0;
constexpr size_t kIdxY  = 1;
constexpr size_t kIdxDy = 2;
constexpr size_t kIdxDx = 3;

struct PoolProblem
{
    GraphKind kind                            = GraphKind::PoolFwd;
    miopenPoolingMode_t mode                  = miopenPoolingMax;
    miopenIndexType_t indexType               = miopenIndexUint8;
    miopenPoolingWorkspaceIndexMode_t idxMode = miopenPoolingWorkspaceIndexMask;
    std::vector<int64_t> window;
    std::vector<int64_t> pads;
    std::vector<int64_t> strides;
    // Max pooling that writes (forward) or reads (backward) an index.
    bool hasIndex = false;
    std::vector<TensorInfo> tensors;

    bool IsForward() const { return kind == GraphKind::PoolFwd; }
    // The tensor the window slides over, and the one it produces.
    const TensorInfo& Input() const { return tensors[IsForward() ? kIdxX : kIdxDx]; }
    const TensorInfo& Output() const { return tensors[IsForward() ? kIdxY : kIdxDy]; }
};

// MIOpen's packed test: the elements exactly fill the span the strides reach.
// It is computed in the same unsigned 64-bit arithmetic MIOpen uses, so the two
// agree even where the products wrap. Batchnorm keeps the same helper local.
bool IsPacked(const TensorInfo& info)
{
    const auto vector = static_cast<uint64_t>(info.vectorLength);
    uint64_t count    = 1;
    uint64_t span     = 0;
    for(size_t i = 0; i < info.dims.size(); ++i)
    {
        if(info.dims[i] <= 0)
            return false;
        count *= static_cast<uint64_t>(info.dims[i]);
        span += static_cast<uint64_t>(info.dims[i] - 1) * static_cast<uint64_t>(info.strides[i]);
    }
    return vector * count == vector + span;
}

int64_t ElementCount(const std::vector<int64_t>& dims, size_t first = 0)
{
    int64_t count = 1;
    for(size_t i = first; i < dims.size(); ++i)
        count *= dims[i];
    return count;
}

enum class Layout
{
    Nchw, // NCHW or NCDHW, packed
    Nhwc, // NHWC or NDHWC, packed
    Other,
};

// The strides of a packed tensor with `dims` = {N, C, spatial...}, in the NCHW
// order or the channels-last order.
std::vector<int64_t> PackedStrides(const std::vector<int64_t>& dims, bool channelsLast)
{
    const size_t rank = dims.size();
    std::vector<int64_t> strides(rank, 1);
    int64_t running = 1;
    if(!channelsLast)
    {
        for(size_t i = rank; i-- > 0;)
        {
            strides[i] = running;
            running *= dims[i];
        }
        return strides;
    }
    strides[1] = running;
    running *= dims[1];
    for(size_t i = rank; i-- > 2;)
    {
        strides[i] = running;
        running *= dims[i];
    }
    strides[0] = running;
    return strides;
}

// A tensor that fits both layouts, which only happens when its dims make them
// the same, counts as NCHW.
Layout LayoutOf(const TensorInfo& info)
{
    if(info.dims.size() < 3 || !IsPacked(info))
        return Layout::Other;
    if(info.strides == PackedStrides(info.dims, false))
        return Layout::Nchw;
    if(info.strides == PackedStrides(info.dims, true))
        return Layout::Nhwc;
    return Layout::Other;
}

// MIOpen's output size along one dimension: the window count with floor division
// of a possibly negative numerator, and at least 1.
int64_t ExpectedOutput(int64_t in, int64_t pad, int64_t window, int64_t stride)
{
    return std::max<int64_t>(1, (in + 2 * pad - window) / stride + 1);
}

bool IsSolverIoType(miopenDataType_t type)
{
    return type == miopenFloat || type == miopenHalf || type == miopenBFloat16;
}

bool IsKnownMode(miopenPoolingMode_t mode)
{
    return mode == miopenPoolingMax || mode == miopenPoolingAverage ||
           mode == miopenPoolingAverageInclusive;
}

bool ToResampleMode(miopenPoolingMode_t mode, fe::ResampleMode& out)
{
    if(mode == miopenPoolingMax)
        out = fe::ResampleMode::MAXPOOL;
    else if(mode == miopenPoolingAverage)
        out = fe::ResampleMode::AVGPOOL_EXCLUDE_PADDING;
    else if(mode == miopenPoolingAverageInclusive)
        out = fe::ResampleMode::AVGPOOL_INCLUDE_PADDING;
    else
        return false;
    return true;
}

// The hipDNN type that holds an index of MIOpen's `type` bit for bit. An
// unsigned MIOpen index and its signed twin differ only in how a value above the
// signed maximum reads, and the kernels only store, compare and write -1, so
// the bytes agree. hipDNN has no 16-bit integer, and its frontend takes only
// INT8 and INT32 as an index.
bool ToHipdnnIndexType(miopenIndexType_t type, fe::DataType& out)
{
    if(type == miopenIndexUint8)
        out = fe::DataType::INT8;
    else if(type == miopenIndexUint32)
        out = fe::DataType::INT32;
    else
        return false;
    return true;
}

const char* IndexTypeName(miopenIndexType_t type)
{
    if(type == miopenIndexUint8)
        return "Uint8";
    if(type == miopenIndexUint16)
        return "Uint16";
    if(type == miopenIndexUint32)
        return "Uint32";
    if(type == miopenIndexUint64)
        return "Uint64";
    return "unknown";
}

// The bytes of one index, or 0 for a type MIOpen does not define.
size_t IndexBytes(miopenIndexType_t type)
{
    if(type == miopenIndexUint8)
        return 1;
    if(type == miopenIndexUint16)
        return 2;
    if(type == miopenIndexUint32)
        return 4;
    if(type == miopenIndexUint64)
        return 8;
    return 0;
}

// The largest value of the index type, which MIOpen reserves as a "ghost" that
// backward never matches.
size_t IndexMax(miopenIndexType_t type)
{
    const size_t bytes = IndexBytes(type);
    return bytes >= sizeof(size_t) ? std::numeric_limits<size_t>::max()
                                   : (size_t{1} << (8 * bytes)) - 1;
}

const char* ReadPooling(miopenPoolingDescriptor_t desc, PoolProblem& problem)
{
    int count                = 0;
    miopenPoolingMode_t mode = miopenPoolingMax;
    if(miopenGetNdPoolingDescriptor_impl(desc, 0, &mode, &count, nullptr, nullptr, nullptr) !=
           miopenStatusSuccess ||
       count < 1)
        return "could not read the MIOpen pooling descriptor";

    const auto size = static_cast<size_t>(count);
    std::vector<int> window(size);
    std::vector<int> pads(size);
    std::vector<int> strides(size);
    int readCount = 0;
    if(miopenGetNdPoolingDescriptor_impl(
           desc, count, &mode, &readCount, window.data(), pads.data(), strides.data()) !=
       miopenStatusSuccess)
        return "could not read the MIOpen pooling descriptor";
    if(miopenGetPoolingIndexType_impl(desc, &problem.indexType) != miopenStatusSuccess ||
       miopenGetPoolingWorkSpaceIndexMode_impl(desc, &problem.idxMode) != miopenStatusSuccess)
        return "could not read the MIOpen pooling descriptor";

    problem.mode = mode;
    problem.window.assign(window.begin(), window.end());
    problem.pads.assign(pads.begin(), pads.end());
    problem.strides.assign(strides.begin(), strides.end());
    return nullptr;
}

const char* ReadProblem(PoolProblem& problem,
                        miopenPoolingDescriptor_t poolDesc,
                        std::initializer_list<miopenTensorDescriptor_t> descs)
{
    if(const char* reason = ReadPooling(poolDesc, problem))
        return reason;
    problem.tensors.resize(descs.size());
    auto tensor = problem.tensors.begin();
    for(miopenTensorDescriptor_t desc : descs)
    {
        if(ReadTensor(desc, *tensor++) != miopenStatusSuccess)
            return "could not read the MIOpen descriptors";
    }
    return nullptr;
}

// MIOpen reads each scale factor as a float and compares it exactly, so an exact
// float compare rejects the same values, with the status MIOpen gives. MIOpen
// would dereference a null one, so there is no status to match, and BadParm is
// the honest answer.
miopenStatus_t CheckScaleFactors(const void* alpha, const void* beta)
{
    if(alpha == nullptr || beta == nullptr)
        return RecordFailure(miopenStatusBadParm, "pooling alpha and beta must not be null");
    if(!ScalarEquals(alpha, miopenFloat, 1.0) || !ScalarEquals(beta, miopenFloat, 0.0))
        return RecordFailure(miopenStatusUnknownError, "Only alpha=1 and beta=0 is supported");
    return miopenStatusSuccess;
}

// MIOpen reads the dimension count from x on forward and from dy on backward.
miopenStatus_t CheckRank(const PoolProblem& problem)
{
    const size_t rank = problem.IsForward() ? problem.tensors[kIdxX].dims.size()
                                            : problem.tensors[kIdxDy].dims.size();
    if(rank == 4 || rank == 5)
        return miopenStatusSuccess;
    return RecordFailure(miopenStatusUnknownError, "Unsupported pooling dimension");
}

// MIOpen reads the window, pads and strides as long as the tensors' spatial
// rank, so a descriptor of another rank makes it read out of bounds. There is no
// status to match.
miopenStatus_t CheckDescriptorRank(const PoolProblem& problem)
{
    const size_t spatial = problem.window.size();
    for(const TensorInfo& tensor : problem.tensors)
    {
        if(tensor.dims.size() != spatial + 2)
            return RecordFailure(miopenStatusBadParm,
                                 "the pooling descriptor must have two dimensions fewer than the "
                                 "tensors");
    }
    return miopenStatusSuccess;
}

// MIOpen's forward checks that the index type can count the positions it would
// store, and that a workspace was given, before it looks for a solver. It reads
// the index type for every forward call.
miopenStatus_t CheckForwardIndex(const PoolProblem& problem, const void* workSpace)
{
    if(IndexBytes(problem.indexType) == 0)
        return RecordFailure(miopenStatusUnknownError, "not belong to any case");
    if(!problem.hasIndex)
        return miopenStatusSuccess;

    const size_t indexMax = IndexMax(problem.indexType);
    // MIOpen compares against an int, so the products wrap the way int does.
    const int64_t windowVolume = ElementCount(problem.window);
    const int64_t imageVolume  = ElementCount(problem.tensors[kIdxX].dims, 2);
    const bool windowTooBig    = problem.idxMode == miopenPoolingWorkspaceIndexMask &&
                              indexMax <= static_cast<size_t>(static_cast<int>(windowVolume));
    const bool imageTooBig = problem.idxMode == miopenPoolingWorkspaceIndexImage &&
                             indexMax <= static_cast<size_t>(static_cast<int>(imageVolume));
    if(windowTooBig || imageTooBig)
        return RecordFailure(miopenStatusUnknownError,
                             "Index range not enough for max pooling bwd");
    if(workSpace == nullptr)
        return RecordFailure(miopenStatusUnknownError,
                             "workSpace cannot be NULL in Forward Pooling MAX mode when backward "
                             "pass is requested");
    return miopenStatusSuccess;
}

// When no MIOpen solver applies, MIOpen fails with NotImplemented ("No solver
// found"), so the forwarded call does too.
miopenStatus_t CheckSolverExists(const PoolProblem& problem)
{
    const TensorInfo& x = problem.tensors[kIdxX];
    const TensorInfo& y = problem.tensors[kIdxY];
    if(!IsKnownMode(problem.mode))
        return RecordFailure(miopenStatusNotImplemented,
                             "MIOpen has no pooling solver for this mode");
    if(!IsSolverIoType(x.dataType) || x.dataType != y.dataType)
        return RecordFailure(miopenStatusNotImplemented,
                             "MIOpen has no pooling solver for these data types");
    // Neither backward solver accepts a mask index on 3-D pooling.
    if(!problem.IsForward() && problem.mode == miopenPoolingMax && x.dims.size() == 5 &&
       problem.idxMode == miopenPoolingWorkspaceIndexMask)
        return RecordFailure(miopenStatusNotImplemented,
                             "MIOpen has no 3-D max pooling backward solver for mask indices");
    return miopenStatusSuccess;
}

// The inputs MIOpen would crash on, and so has no status for.
miopenStatus_t CheckArguments(const PoolProblem& problem,
                              const void* first,
                              const void* second,
                              const void* workSpace)
{
    if(first == nullptr || second == nullptr)
        return RecordFailure(miopenStatusBadParm,
                             problem.IsForward() ? "pooling x and y must not be null"
                                                 : "pooling dy and dx must not be null");
    if(!problem.IsForward() && problem.hasIndex && workSpace == nullptr)
        return RecordFailure(miopenStatusBadParm,
                             "pooling backward of max pooling needs the workspace that forward "
                             "filled");
    for(size_t i = 0; i < problem.window.size(); ++i)
    {
        if(problem.window[i] < 1 || problem.strides[i] < 1 || problem.pads[i] < 0)
            return RecordFailure(miopenStatusBadParm,
                                 "pooling windows and strides must be positive and pads must not "
                                 "be negative");
    }
    return miopenStatusSuccess;
}

// What hipDNN cannot express of what MIOpen accepts. An empty string means the
// problem can run.
std::string CheckSupported(const PoolProblem& problem)
{
    const std::vector<TensorInfo>& tensors = problem.tensors;
    if(const char* reason = CheckTensorLayouts(tensors))
        return reason;

    const TensorInfo& in  = problem.Input();
    const TensorInfo& out = problem.Output();
    if(!problem.IsForward())
    {
        const miopenDataType_t type = tensors[kIdxX].dataType;
        if(tensors[kIdxDy].dataType != type || tensors[kIdxDx].dataType != type)
            return "hipDNN pooling backward needs x, dy and dx in one data type";
        if(tensors[kIdxX].dims != in.dims || tensors[kIdxY].dims != out.dims)
            return "hipDNN pooling backward needs dx shaped like x and dy shaped like y";
    }

    const Layout inLayout  = LayoutOf(in);
    const Layout outLayout = LayoutOf(out);
    if(inLayout == Layout::Other || outLayout == Layout::Other)
        return "hipDNN pooling supports only packed NCHW, NHWC, NCDHW and NDHWC tensors";
    if(inLayout != outLayout)
        return "hipDNN pooling needs both tensors in the same layout";

    // MIOpen's debug builds assert that the window fits the padded input, and
    // its release builds clamp the output to one window.
    for(size_t i = 0; i < problem.window.size(); ++i)
    {
        if(in.dims[i + 2] + 2 * problem.pads[i] < problem.window[i])
            return "hipDNN pooling does not support a window larger than the padded input";
    }
    // MIOpen does not check the output shape: it computes whatever y says. hipDNN
    // infers its output from the padding, so only MIOpen's own shape is served.
    // With the window fitting, post-padding equal to the pre-padding gives hipDNN
    // the same count: (in + 2 pad - window) / stride + 1.
    if(out.dims[0] != in.dims[0] || out.dims[1] != in.dims[1])
        return "hipDNN pooling needs y to keep x's batch and channel counts";
    for(size_t i = 0; i < problem.window.size(); ++i)
    {
        const int64_t expected =
            ExpectedOutput(in.dims[i + 2], problem.pads[i], problem.window[i], problem.strides[i]);
        if(out.dims[i + 2] != expected)
            return "hipDNN pooling supports only the output shape MIOpen derives from x";
    }

    // A window that lies wholly in the padding has no maximum. MIOpen stores
    // index 0 for it and a value hipDNN's kernels do not share, and hipDNN
    // stores -1.
    if(problem.mode == miopenPoolingMax)
    {
        for(size_t i = 0; i < problem.window.size(); ++i)
        {
            if(problem.pads[i] >= problem.window[i])
                return "hipDNN max pooling does not support padding of a window or more";
        }
    }

    if(!problem.hasIndex)
        return {};

    if(problem.idxMode != miopenPoolingWorkspaceIndexImage)
        return "hipDNN pooling indices are positions in the image, so mask mode (the 2-D "
               "default) is not forwarded; set miopenPoolingWorkspaceIndexImage";
    // MIOpen stores the index of an NHWC tensor in NCHW order, and hipDNN stores
    // it in the layout of y.
    if(outLayout != Layout::Nchw)
        return "hipDNN max pooling indices are forwarded only for NCHW and NCDHW tensors";
    fe::DataType indexType{};
    if(!ToHipdnnIndexType(problem.indexType, indexType))
        return std::string("hipDNN has no integer type for a ") + IndexTypeName(problem.indexType) +
               " index";
    // The image positions must be distinct values of the index type, short of
    // the one reserved for "no element".
    const int64_t volume = ElementCount(in.dims, 2);
    const bool fits      = problem.indexType == miopenIndexUint8
                               ? static_cast<size_t>(volume) < IndexMax(problem.indexType)
                               : volume <= std::numeric_limits<int32_t>::max();
    if(!fits)
        return std::string("a ") + IndexTypeName(problem.indexType) +
               " index cannot hold the positions of this image";
    return {};
}

// The provider serves a tensor only when its pointer is 16-byte aligned: hipDNN's backend refuses
// a pointer that does not meet the alignment the graph declares, which is 16 bytes unless the
// graph says otherwise, and the provider declines any graph that declares less. MIOpen takes
// any pointer, so a workspace cut from the middle of a larger buffer is served natively and
// refused here. An empty string means every pointer is aligned.
constexpr uintptr_t kRequiredAlignment = 16;

std::string CheckPointers(const std::initializer_list<std::pair<const char*, const void*>>& buffers)
{
    for(const auto& [name, pointer] : buffers)
    {
        if(pointer != nullptr && reinterpret_cast<uintptr_t>(pointer) % kRequiredAlignment != 0)
            return std::string("hipDNN pooling needs a 16-byte aligned ") + name + " pointer";
    }
    return {};
}

PlanKey MakePlanKey(miopenHandle_t handle, const PoolProblem& problem)
{
    PlanKey key;
    key.handle                = handle;
    std::vector<int64_t>& out = key.problem;
    out.push_back(static_cast<int64_t>(problem.kind));
    out.push_back(static_cast<int64_t>(problem.mode));
    AppendList(out, problem.window);
    AppendList(out, problem.pads);
    AppendList(out, problem.strides);
    // The index type fixes the index tensor's type, so it is part of the plan
    // when there is an index and is left out when there is none. The index mode
    // never reaches the graph: image mode is the only one forwarded.
    out.push_back(problem.hasIndex ? static_cast<int64_t>(problem.indexType) : -1);
    const std::array<size_t, 2> forward  = {kIdxX, kIdxY};
    const std::array<size_t, 2> backward = {kIdxDy, kIdxDx};
    for(size_t index : problem.IsForward() ? forward : backward)
        AppendTensor(out, problem.tensors[index]);
    return key;
}

template <class Attributes>
void SetWindow(Attributes& attributes, const PoolProblem& problem, fe::ResampleMode mode)
{
    // Max pooling never selects a padded element. Average pooling adds zeros and
    // divides by the count its mode names, whatever the padding mode.
    attributes.set_resample_mode(mode)
        .set_padding_mode(mode == fe::ResampleMode::MAXPOOL ? fe::PaddingMode::NEG_INF_PAD
                                                            : fe::PaddingMode::ZERO_PAD)
        .set_window(problem.window)
        .set_stride(problem.strides)
        .set_pre_padding(problem.pads)
        .set_post_padding(problem.pads);
}

bool PopulateForward(const PoolProblem& problem,
                     fe::ResampleMode mode,
                     fe::DataType ioType,
                     fe::graph::Graph& graph)
{
    auto x = MakeTensor(problem.tensors[kIdxX], ioType, kUidX);
    fe::graph::ResampleFwdAttributes attributes;
    SetWindow(attributes, problem, mode);

    std::shared_ptr<fe::graph::TensorAttributes> y;
    if(problem.hasIndex)
    {
        fe::DataType indexType{};
        if(!ToHipdnnIndexType(problem.indexType, indexType))
            return false;
        attributes.set_generate_index(true);
        auto [result, index] = graph.resample(x, attributes);
        y                    = result;
        // The index has y's shape and layout.
        if(!MarkOutput(index, problem.tensors[kIdxY], indexType, kUidIndex))
            return false;
    }
    else
    {
        y = graph.resample_fwd(x, attributes);
    }
    return MarkOutput(y, problem.tensors[kIdxY], ioType, kUidY);
}

bool PopulateBackward(const PoolProblem& problem,
                      fe::ResampleMode mode,
                      fe::DataType ioType,
                      fe::graph::Graph& graph)
{
    auto dy = MakeTensor(problem.tensors[kIdxDy], ioType, kUidDy);
    fe::graph::ResampleBwdAttributes attributes;
    SetWindow(attributes, problem, mode);

    std::shared_ptr<fe::graph::TensorAttributes> index;
    if(problem.hasIndex)
    {
        fe::DataType indexType{};
        if(!ToHipdnnIndexType(problem.indexType, indexType))
            return false;
        index = MakeTensor(problem.tensors[kIdxDy], indexType, kUidIndex);
    }
    auto dx = graph.resample_bwd(dy, attributes, index);
    return MarkOutput(dx, problem.tensors[kIdxDx], ioType, kUidDx);
}

bool PopulateGraph(const PoolProblem& problem, fe::graph::Graph& graph)
{
    fe::DataType ioType{};
    if(!ToHipdnnDataType(problem.tensors[kIdxX].dataType, ioType))
        return false;
    fe::ResampleMode mode{};
    if(!ToResampleMode(problem.mode, mode))
        return false;

    // The hip-kernel-provider's resample engine computes in FLOAT, as MIOpen's
    // kernels accumulate half and bfloat16 averages.
    graph.set_io_data_type(ioType)
        .set_compute_data_type(fe::DataType::FLOAT)
        .set_intermediate_data_type(fe::DataType::FLOAT);

    return problem.IsForward() ? PopulateForward(problem, mode, ioType, graph)
                               : PopulateBackward(problem, mode, ioType, graph);
}

miopenStatus_t
RunProblem(miopenHandle_t handle, const PoolProblem& problem, VariantPack& variantPack)
{
    // The caller's workspace holds the index and is bound as a tensor above, so
    // it is not hipDNN's engine workspace. Resample needs none, and a handle
    // buffer covers an engine that does.
    return RunCachedGraph(
        handle,
        MakePlanKey(handle, problem),
        [&problem](fe::graph::Graph& graph) { return PopulateGraph(problem, graph); },
        variantPack,
        nullptr,
        0);
}

} // namespace

miopenStatus_t PoolingForward(miopenHandle_t handle,
                              const miopenPoolingDescriptor_t poolDesc,
                              const void* alpha,
                              const miopenTensorDescriptor_t xDesc,
                              const void* x,
                              const void* beta,
                              const miopenTensorDescriptor_t yDesc,
                              void* y,
                              bool do_backward,
                              void* workSpace,
                              size_t workSpaceSize)
{
    if(!IsAvailable())
        return RecordFailure(miopenStatusInternalError, "hipDNN forwarding is unavailable");

    // MIOpen dereferences these first.
    if(handle == nullptr || poolDesc == nullptr || xDesc == nullptr || yDesc == nullptr)
        return RecordFailure(miopenStatusBadParm, "Dereferencing nullptr");

    PoolProblem problem;
    problem.kind = GraphKind::PoolFwd;
    if(const char* reason = ReadProblem(problem, poolDesc, {xDesc, yDesc}))
        return RecordFailure(miopenStatusBadParm, reason);
    problem.hasIndex = problem.mode == miopenPoolingMax && do_backward;

    if(const miopenStatus_t status = CheckScaleFactors(alpha, beta); status != miopenStatusSuccess)
        return status;
    if(const miopenStatus_t status = CheckRank(problem); status != miopenStatusSuccess)
        return status;
    if(const miopenStatus_t status = CheckDescriptorRank(problem); status != miopenStatusSuccess)
        return status;
    if(const miopenStatus_t status = CheckForwardIndex(problem, workSpace);
       status != miopenStatusSuccess)
        return status;
    if(const miopenStatus_t status = CheckSolverExists(problem); status != miopenStatusSuccess)
        return status;
    if(const miopenStatus_t status = CheckArguments(problem, x, y, workSpace);
       status != miopenStatusSuccess)
        return status;

    if(const std::string reason = CheckSupported(problem); !reason.empty())
        return RecordFailure(miopenStatusUnsupportedOp, reason);
    if(const std::string reason = CheckPointers(
           {{"x", x}, {"y", y}, {"workspace", problem.hasIndex ? workSpace : nullptr}});
       !reason.empty())
        return RecordFailure(miopenStatusUnsupportedOp, reason);

    // MIOpen does not compare the size it is given with anything, so a short
    // workspace is overrun. The index is the only thing written to it.
    if(problem.hasIndex)
    {
        const size_t needed = static_cast<size_t>(ElementCount(problem.tensors[kIdxY].dims)) *
                              IndexBytes(problem.indexType);
        if(workSpaceSize < needed)
            return RecordFailure(miopenStatusBadParm,
                                 "the pooling workspace is smaller than the index it must hold");
    }

    VariantPack variantPack{
        {kUidX, const_cast<void*>(x)},
        {kUidY, y},
    };
    if(problem.hasIndex)
        variantPack.emplace(kUidIndex, workSpace);
    return RunProblem(handle, problem, variantPack);
}

miopenStatus_t PoolingBackward(miopenHandle_t handle,
                               const miopenPoolingDescriptor_t poolDesc,
                               const void* alpha,
                               const miopenTensorDescriptor_t yDesc,
                               const void* /*y*/,
                               const miopenTensorDescriptor_t dyDesc,
                               const void* dy,
                               const miopenTensorDescriptor_t xDesc,
                               const void* /*x*/,
                               const void* beta,
                               const miopenTensorDescriptor_t dxDesc,
                               void* dx,
                               void* workSpace)
{
    if(!IsAvailable())
        return RecordFailure(miopenStatusInternalError, "hipDNN forwarding is unavailable");

    if(handle == nullptr || poolDesc == nullptr || yDesc == nullptr || dyDesc == nullptr ||
       xDesc == nullptr || dxDesc == nullptr)
        return RecordFailure(miopenStatusBadParm, "Dereferencing nullptr");

    PoolProblem problem;
    problem.kind = GraphKind::PoolBwd;
    if(const char* reason = ReadProblem(problem, poolDesc, {xDesc, yDesc, dyDesc, dxDesc}))
        return RecordFailure(miopenStatusBadParm, reason);
    problem.hasIndex = problem.mode == miopenPoolingMax;

    if(const miopenStatus_t status = CheckScaleFactors(alpha, beta); status != miopenStatusSuccess)
        return status;
    if(const miopenStatus_t status = CheckRank(problem); status != miopenStatusSuccess)
        return status;
    if(const miopenStatus_t status = CheckDescriptorRank(problem); status != miopenStatusSuccess)
        return status;
    if(const miopenStatus_t status = CheckSolverExists(problem); status != miopenStatusSuccess)
        return status;
    if(const miopenStatus_t status = CheckArguments(problem, dy, dx, workSpace);
       status != miopenStatusSuccess)
        return status;

    if(const std::string reason = CheckSupported(problem); !reason.empty())
        return RecordFailure(miopenStatusUnsupportedOp, reason);
    if(const std::string reason = CheckPointers(
           {{"dy", dy}, {"dx", dx}, {"workspace", problem.hasIndex ? workSpace : nullptr}});
       !reason.empty())
        return RecordFailure(miopenStatusUnsupportedOp, reason);

    VariantPack variantPack{
        {kUidDy, const_cast<void*>(dy)},
        {kUidDx, dx},
    };
    if(problem.hasIndex)
        variantPack.emplace(kUidIndex, workSpace);
    return RunProblem(handle, problem, variantPack);
}

} // namespace hipdnn
} // namespace wrapper
} // namespace miopen
