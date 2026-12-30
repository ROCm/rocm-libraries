// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

// Production-side workarounds for known MIOpen-provider issues. Each macro is
// keyed by its tracking issue (a GitHub issue number or an ALMIOPEN ticket) so it
// is easy to grep and remove once the underlying problem is fixed. The test-side
// helpers for issue 6979 live in `tests/common/TestWorkarounds.hpp` (kept
// separate so production TUs never pull in gtest).
//
// ----------------------------------------------------------------------------
// ROCm/rocm-libraries#5409 — MIOpen Conv-Bias-Activation (CBA) fusion produces
// incorrect/unsupported results on gfx90a (also covers 2-node CB and CA paths
// because all conv-fusion variants route through MiopenConvFwdBiasActivPlan-
// Builder). Until upstream fix lands, we early-return `false` from the plan
// builder's isApplicable() so engine selection skips the MIOpen CBA path on
// gfx90a.
//
// REJECT_IF_WORKAROUND_ISSUE_5409(handle) must only be invoked from a function
// whose return type is `bool` (or convertible from `false`) since it contains
// a `return`. CBA-specific test TUs observe the resulting "no engine applicable"
// outcome via the test-side issue 6979 helpers (see TestWorkarounds.hpp).
//
// Issue 5409 (this file) is gfx90a-specific. Issue 6979 (test-side) tracks the
// broader CBA capability gap across architectures — gfx90a (covered by 5409)
// plus gfx1151 / RDNA archs that lack CK fusion kernels. The two are decoupled:
// fixing 5409 only removes the gfx90a REJECT here; the 6979 test-side skip
// stays in place until CK fusion kernels exist for the remaining archs.
//
// To remove after the 5409 fix: delete this section and its macro, drop the
// include from MiopenConvFwdBiasActivPlanBuilder.cpp and
// MiopenConvFwdBiasResAddActivPlanBuilder.cpp, and remove the
// REJECT_IF_WORKAROUND_ISSUE_5409 call sites; delete this file only once no
// other workaround remains. Before removing #5409 from
// MiopenConvFwdBiasResAddActivPlanBuilder.cpp, verify
// TestGpuMiopenConvFwdBiasResAddActiv*, Variant5, and Variant7
// (FP32/FP16/BF16, 2D NHWC and 3D NDHWC) on gfx90a and update
// dnn-providers/miopen-provider/docs/OperationSupport.md and
// projects/hipdnn/docs/user-guides/reference/miopen-plugin.rst. The test-side
// 6979 helpers stay until that issue is independently resolved.
// `git grep WORKAROUND_ISSUE_5409` finds them all.
// ----------------------------------------------------------------------------
// ROCm/rocm-libraries#16024 — MIOpen's forward activation reads a pair of
// tensors that is not both packed through its strided addressing only when the
// N stride exceeds C*H*W. Its network config for a non-packed problem carries
// neither the strides nor the solver id, and a cached invoker is reused for a
// later problem without an applicability check, so one problem can run another
// problem's kernel. The unary activation applicability check therefore
// declines every pair that is not both packed. Applies on all arches (no
// gating).
//
// REJECT_IF_WORKAROUND_ISSUE_16024(inputTensor, outputTensor) takes the two
// flatbuffer TensorAttributes of the activation and must only be invoked from
// a function whose return type is `bool` since it contains a `return`. It runs
// after the generic tensor checks, which already guarantee equal dims, and
// equal strides on non-unit axes for a packed pair; so "both packed" is
// exactly "packed with one layout".
//
// To remove after the 16024 fix: delete the REJECT_IF_WORKAROUND_ISSUE_16024
// call site and this block. The two-dimensional-shortcut and rank-1 blocks in
// MiopenUnaryActivationChecks.cpp remain the guards for ActivFwdSolver0.
// `git grep WORKAROUND_ISSUE_16024` finds them all.
// ----------------------------------------------------------------------------
// ROCm/rocm-libraries#16023 — MIOpen's packed activation network config runs
// its shape fields together without separators, so different shapes, such as
// {8,768} and {68,9}, share one key and a later problem runs the first
// problem's cached invoker, writing past its output. Abs and Identity avoid it
// by running as one {1, 1, 1, N} view, whose key is unique per element count.
// The view is exact only after the dense-layout checks in
// MiopenUnaryActivationChecks.cpp. Applies on all arches (no gating).
//
// To remove after the 16023 fix: delete WORKAROUND_ISSUE_16023_USES_FLAT_VIEW and
// this block; the compiler then flags both uses, which go back to the graph's own
// descriptors and tensor checks like the other modes. Then delete the unused flat
// tensor check and checkedFlatElementCount, update the flat-mode unit tests, and drop the
// dense-layout and INT32_MAX wording of ABS and IDENTITY from the Unary docs notes.
// `git grep WORKAROUND_ISSUE_16023` finds them all.
// ----------------------------------------------------------------------------
// ROCm/rocm-libraries#16803 — MIOpen caches the invoker of a fused batchnorm
// (forward training, inference and backward) under a network config that holds
// the activation mode but not the activation parameters, and the cached invoker
// reads those parameters from the problem it was built with. A later graph with
// the same shapes, data types and activation mode but different clip values
// therefore runs with the first graph's clips and returns wrong results with no
// error. The provider cannot make the parameters part of the key, so it declines
// the case it enabled for batchnorm fusion in #16513: a ReLU with a non-zero
// `relu_lower_clip`, no `relu_upper_clip` and no leaky slope, which maps to CLAMP
// with the float maximum as its upper bound. A ReLU with both clips, with only an
// upper clip or with no clip is unchanged, and so are the unary activation and the
// convolution + (bias) + activation paths, which pass their parameters with each
// call.
//
// REJECT_IF_WORKAROUND_ISSUE_16803(activationAttributes) takes the flatbuffer
// PointwiseAttributes of the fused ReLU. It declines by throwing a
// HipdnnPluginException, so it must only be invoked from the batchnorm
// activation-mode check, whose callers turn an exception into "not applicable".
// It runs after the leaky-ReLU check.
//
// To remove after the 16803 fix: delete the REJECT_IF_WORKAROUND_ISSUE_16803
// call site and this block, and restore the "AcceptsReluLowerClipOnly" cases of
// the batchnorm activation-mode tests. `git grep WORKAROUND_ISSUE_16803` finds
// them all.
// ----------------------------------------------------------------------------

#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_plugin_sdk/ArchMatch.hpp>
#include <hipdnn_plugin_sdk/DeviceQuery.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>

#include <cstdint>
#include <exception>
#include <initializer_list>
#include <limits>
#include <string_view>
#include <vector>

#define REJECT_IF_WORKAROUND_ISSUE_5409(handle)                                            \
    do                                                                                     \
    {                                                                                      \
        try                                                                                \
        {                                                                                  \
            if(::hipdnn_plugin_sdk::archMatches(                                           \
                   ::hipdnn_plugin_sdk::getDeviceArch((handle).getStream()),               \
                   "gfx90a",                                                               \
                   ::hipdnn_plugin_sdk::ArchMatchMode::PREFIX))                            \
            {                                                                              \
                HIPDNN_PLUGIN_LOG_INFO("Plan builder disabled on gfx90a (issue 5409)");    \
                return false;                                                              \
            }                                                                              \
        }                                                                                  \
        catch(const std::exception& issue_5409_e)                                          \
        {                                                                                  \
            HIPDNN_PLUGIN_LOG_INFO(                                                        \
                "Arch query failed; treating as not-applicable: " << issue_5409_e.what()); \
            return false;                                                                  \
        }                                                                                  \
    } while(0)

#define REJECT_IF_WORKAROUND_ISSUE_16024(inputTensor, outputTensor)                          \
    do                                                                                       \
    {                                                                                        \
        const std::vector<int64_t> issue_16024_inDims((inputTensor).dims()->begin(),         \
                                                      (inputTensor).dims()->end());          \
        const std::vector<int64_t> issue_16024_inStrides((inputTensor).strides()->begin(),   \
                                                         (inputTensor).strides()->end());    \
        const std::vector<int64_t> issue_16024_outDims((outputTensor).dims()->begin(),       \
                                                       (outputTensor).dims()->end());        \
        const std::vector<int64_t> issue_16024_outStrides((outputTensor).strides()->begin(), \
                                                          (outputTensor).strides()->end());  \
        if(!::hipdnn_data_sdk::utilities::isTensorPacked(issue_16024_inDims,                 \
                                                         issue_16024_inStrides)              \
           || !::hipdnn_data_sdk::utilities::isTensorPacked(issue_16024_outDims,             \
                                                            issue_16024_outStrides))         \
        {                                                                                    \
            HIPDNN_PLUGIN_LOG_INFO(                                                          \
                "Unary activation plan builder declines a pair that is not both packed "     \
                "(issue 16024)");                                                            \
            return false;                                                                    \
        }                                                                                    \
    } while(0)

#define REJECT_IF_WORKAROUND_ISSUE_16803(activationAttributes)                              \
    do                                                                                      \
    {                                                                                       \
        const auto& issue_16803_attrs = (activationAttributes);                             \
        if(!issue_16803_attrs.relu_upper_clip().has_value()                                 \
           && issue_16803_attrs.relu_lower_clip().has_value()                               \
           && *issue_16803_attrs.relu_lower_clip() != 0.f)                                  \
        {                                                                                   \
            throw ::hipdnn_plugin_sdk::HipdnnPluginException(                               \
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,                                             \
                "Batchnorm fused ReLU with a non-zero lower_clip and no upper_clip is not " \
                "supported (issue 16803).");                                                \
        }                                                                                   \
    } while(0)

#define WORKAROUND_ISSUE_16023_USES_FLAT_VIEW(mode)                       \
    ((mode) == ::hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::ABS \
     || (mode) == ::hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::IDENTITY)

// ALMIOPEN-3572: MIOpen's standalone ELU forward is incorrect for negative inputs.
#define REJECT_IF_WORKAROUND_ALMIOPEN_3572()                                                   \
    do                                                                                         \
    {                                                                                          \
        HIPDNN_PLUGIN_LOG_INFO(                                                                \
            "Standalone ELU forward declined: MIOpen produces incorrect results for negative " \
            "inputs");                                                                         \
        return false;                                                                          \
    } while(0)

// ALMIOPEN-3647: MIOpen's standalone Softplus forward is incorrect for negative inputs.
#define REJECT_IF_WORKAROUND_ALMIOPEN_3647()                                               \
    do                                                                                     \
    {                                                                                      \
        HIPDNN_PLUGIN_LOG_INFO(                                                            \
            "Standalone Softplus forward declined: MIOpen produces incorrect results for " \
            "negative inputs");                                                            \
        return false;                                                                      \
    } while(0)

// ----------------------------------------------------------------------------
// ALMIOPEN-3295 — MIOpen's tiled pooling forward kernels (MIOpenPooling.cpp,
// MIOpenPoolingND.cpp) pad BFLOAT16 max pooling with 0xFF7F, which is above the
// -FLT_MAX their accumulator starts at. A window whose in-bounds inputs are all
// -inf, NaN or the lowest BFLOAT16 value therefore selects a padded position,
// and the index names it: a negative offset or one that aliases another element.
// Pooling backward would read that index.
//
// WORKAROUND_ALMIOPEN_3295_DECLINES_INDEX(dataType, hasPadding) is true for the
// graphs the resample forward checks decline until the fix lands: BFLOAT16 max
// pooling that requests an index with any non-zero padding. Without padding, or
// without an index, no index can name a padded position.
//
// To remove after the fix: delete this section and its macro, its call site in
// engines/plans/MiopenResampleFwdChecks.cpp (and that file's
// `#include "Workarounds.hpp"` once no workaround there remains), and the decline
// test tagged ALMIOPEN-3295 in tests/engines/plans/TestMiopenResampleFwdChecks.cpp;
// drop the BFLOAT16 aside of the padding-mode comments in that checks file and
// in that test file, which also name the key; drop the BFLOAT16 index rule from
// the Resample Forward notes in docs/OperationSupport.md and
// projects/hipdnn/docs/user-guides/reference/miopen-plugin.rst. `git grep
// ALMIOPEN.3295` finds the code sites.
// ----------------------------------------------------------------------------

#define WORKAROUND_ALMIOPEN_3295_DECLINES_INDEX(dataType, hasPadding) \
    ((dataType) == ::hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16 && (hasPadding))

// ----------------------------------------------------------------------------
// ALMIOPEN-3373 — MIOpen's pooling forward kernels (MIOpenPoolingForwardNaive.cpp,
// and the tiled MIOpenPooling.cpp and MIOpenPoolingND.cpp) compute each window's
// end, start + window, in signed 32-bit arithmetic. The last window of a spatial
// dimension ends at input extent + padding; above INT_MAX the end wraps negative,
// the clamp to the input is lost and the kernel reads past X: a memory fault, or
// a wrong average.
//
// WORKAROUND_ALMIOPEN_3373_DECLINES_EXTENT(inputExtent, padding) is true for the
// spatial dimensions the resample forward checks decline until the fix lands:
// input extent + padding above INT_MAX. Every window end then fits in int.
//
// To remove after the fix: delete this section and its macro, its call site in
// engines/plans/MiopenResampleFwdChecks.cpp (and that file's
// `#include "Workarounds.hpp"` once no workaround there remains), and the tests
// tagged ALMIOPEN-3373 in tests/engines/plans/TestMiopenResampleFwdChecks.cpp;
// drop the extent rule from the Resample Forward notes in
// docs/OperationSupport.md and
// projects/hipdnn/docs/user-guides/reference/miopen-plugin.rst. `git grep
// ALMIOPEN.3373` finds the code sites.
// ----------------------------------------------------------------------------

#define WORKAROUND_ALMIOPEN_3373_DECLINES_EXTENT(inputExtent, padding) \
    (static_cast<int64_t>(inputExtent) + static_cast<int64_t>(padding) \
     > static_cast<int64_t>(::std::numeric_limits<int>::max()))

// ----------------------------------------------------------------------------
// ALMIOPEN-3375 — for average pooling that includes padding, MIOpen's naive
// pooling forward kernel (MIOpenPoolingForwardNaive.cpp) divides by the window
// volume computed as an unsigned 32-bit product. A volume of 2^32 or more wraps,
// so the divisor is 0 (Y is inf or NaN) or a small residue (Y is too large). Windows
// that large fit only the naive kernel, so MIOpen selects it.
//
// WORKAROUND_ALMIOPEN_3375_DECLINES_WINDOW(mode, window) is true for the graphs
// the resample forward checks decline until the fix lands: AVGPOOL_INCLUDE_PADDING
// with a window volume above UINT32_MAX. Max pooling and average pooling that
// excludes padding do not use that product.
//
// To remove after the fix: delete this section, its helper and its macro, its
// call site in engines/plans/MiopenResampleFwdChecks.cpp (and that file's
// `#include "Workarounds.hpp"` once no workaround there remains), and the tests
// tagged ALMIOPEN-3375 in tests/engines/plans/TestMiopenResampleFwdChecks.cpp;
// drop the window-volume rule from the Resample Forward notes in
// docs/OperationSupport.md and
// projects/hipdnn/docs/user-guides/reference/miopen-plugin.rst. `git grep
// ALMIOPEN.3375` finds the code sites.
// ----------------------------------------------------------------------------

namespace miopen_plugin::workaround_almiopen_3375
{

// True when the product of the window values exceeds UINT32_MAX. Every value is in [1, INT_MAX],
// so the running product stays below 2^63 until it passes the limit.
inline bool windowVolumeExceedsUint32(const std::vector<int>& window)
{
    uint64_t volume = 1;
    for(const int value : window)
    {
        volume *= static_cast<uint64_t>(value);
        if(volume > ::std::numeric_limits<uint32_t>::max())
        {
            return true;
        }
    }
    return false;
}

} // namespace miopen_plugin::workaround_almiopen_3375

#define WORKAROUND_ALMIOPEN_3375_DECLINES_WINDOW(mode, window)                               \
    ((mode) == ::hipdnn_flatbuffers_sdk::data_objects::ResampleMode::AVGPOOL_INCLUDE_PADDING \
     && ::miopen_plugin::workaround_almiopen_3375::windowVolumeExceedsUint32(window))

// ----------------------------------------------------------------------------
// ALMIOPEN-3419 — MIOpen's tiled pooling forward solvers decide applicability by
// comparing an estimate of the kernel's private tile with the scratch limit, and
// that estimate can overflow. PoolingForwardNd (3 spatial dimensions,
// src/solver/pooling/forwardNd.cpp) computes each tile dimension,
// (4 - 1) * stride + window, in uint32_t and the byte count in size_t;
// PoolingForward2d (2 spatial dimensions, forward2d.cpp) computes the byte count,
// size * ((16 - 1) * stride_h + window_h) * window_w, in size_t, and adds 64
// bytes of accumulators. A wrapped estimate looks small, MIOpen selects the tiled
// kernel over its naive fallback, and the kernel fails to build.
//
// WORKAROUND_ALMIOPEN_3419_DECLINES_TILE(elementSize, window, stride) is true for
// the channels-first graphs the resample forward checks decline until the fix
// lands: those whose estimate overflows, computed here without wrapping from the
// strides MIOpen receives. Channels-last graphs are already bounded by the
// channels-last tile check.
//
// To remove after the fix: delete this section, its helper and its macro, its
// call site in engines/plans/MiopenResampleFwdChecks.cpp together with the
// `elementSize` computed only for it (and that file's
// `#include "Workarounds.hpp"` once no workaround there remains), and the tests
// tagged ALMIOPEN-3419 in tests/engines/plans/TestMiopenResampleFwdChecks.cpp;
// drop the channels-first tile rule from the Resample Forward notes in
// docs/OperationSupport.md and
// projects/hipdnn/docs/user-guides/reference/miopen-plugin.rst. `git grep
// ALMIOPEN.3419` finds the code sites.
// ----------------------------------------------------------------------------

namespace miopen_plugin::workaround_almiopen_3419
{

// True when MIOpen's tiled pooling forward solver for this rank would overflow while estimating
// its tile. Window and stride values are in [1, INT_MAX], so each tile dimension fits in 64 bits.
inline bool tileEstimateOverflows(size_t elementSize,
                                  const std::vector<int>& window,
                                  const std::vector<int>& stride)
{
    constexpr uint64_t K_SIZE_MAX = ::std::numeric_limits<size_t>::max();
    // MIOpen rounds the tile bytes up to 16, and in 2D adds 16 fp32 accumulators rounded to 16.
    const uint64_t headroom = window.size() == 2 ? 15 + 64 : 15;

    uint64_t bytes = elementSize;
    const auto grow = [&bytes, headroom](uint64_t factor) {
        if(bytes > (K_SIZE_MAX - headroom) / factor)
        {
            return false;
        }
        bytes *= factor;
        return true;
    };

    if(window.size() == 2)
    {
        const uint64_t tileH
            = 15 * static_cast<uint64_t>(stride[0]) + static_cast<uint64_t>(window[0]);
        return !grow(tileH) || !grow(static_cast<uint64_t>(window[1]));
    }

    for(size_t i = 0; i < window.size(); ++i)
    {
        const uint64_t tile
            = 3 * static_cast<uint64_t>(stride[i]) + static_cast<uint64_t>(window[i]);
        if(tile > ::std::numeric_limits<uint32_t>::max() || !grow(tile))
        {
            return true;
        }
    }
    return false;
}

} // namespace miopen_plugin::workaround_almiopen_3419

#define WORKAROUND_ALMIOPEN_3419_DECLINES_TILE(elementSize, window, stride) \
    (::miopen_plugin::workaround_almiopen_3419::tileEstimateOverflows(      \
        (elementSize), (window), (stride)))

// ----------------------------------------------------------------------------
// ALMIOPEN-3449 — MIOpen's tiled pooling forward solvers size their grid from
// the output spatial sizes plus a per-work-item span, in int. PoolingForward2d
// (src/solver/pooling/forward2d.cpp), which MIOpen tries first for 4D pooling,
// adds its tile span to the output height and width; PoolingForwardNd
// (forwardNd.cpp, 5D) adds pix_*_per_work - 1 to each output size. For an output
// size near INT_MAX the sum wraps. For 4D graphs (PoolingForward2d) the global
// work size then exceeds 32 bits and miopenPoolingForward fails with
// miopenStatusInternalError; for 5D graphs (PoolingForwardNd) the block count
// collapses and miopenPoolingForward returns success with most of Y unwritten.
// With the default configurations 4D fails from INT_MAX - 6 and 5D does not
// fail; tuned configurations span up to 128 outputs for 4D and 4 for 5D, so 4D
// fails from INT_MAX - 126 and 5D from INT_MAX - 2. One bound, INT_MAX - 127,
// serves both.
//
// WORKAROUND_ALMIOPEN_3449_DECLINES_OUTPUT(outputExtent) is true for the output
// spatial sizes the resample forward checks decline until the fix lands: above
// INT_MAX - 127. The bound also declines the few such graphs MIOpen would serve
// through its naive kernel (a window too large for the tiled solvers), the cost
// of not modelling MIOpen's solver choice. An output that large fits the element
// count limit only when every other dimension of Y is 1, so the graph has one
// channel and is pooled as channels-first in either layout.
//
// Remove the guard only when the fix covers both PoolingForward2d and
// PoolingForwardNd; after a fix to one solver, make the bound rank-specific
// instead (INT_MAX - 127 for rank 4, INT_MAX - 3 for rank 5).
// To remove after the fix: delete this section and its macro, its call site in
// engines/plans/MiopenResampleFwdChecks.cpp (and that file's
// `#include "Workarounds.hpp"` once no workaround there remains), and the tests
// tagged ALMIOPEN-3449 in tests/engines/plans/TestMiopenResampleFwdChecks.cpp;
// drop the output size rule from the Resample Forward notes in
// docs/OperationSupport.md and
// projects/hipdnn/docs/user-guides/reference/miopen-plugin.rst. `git grep
// ALMIOPEN.3449` finds the code sites.
// ----------------------------------------------------------------------------

#define WORKAROUND_ALMIOPEN_3449_DECLINES_OUTPUT(outputExtent) \
    (static_cast<int64_t>(outputExtent)                        \
     > static_cast<int64_t>(::std::numeric_limits<int>::max()) - 127)

// ----------------------------------------------------------------------------
// Launch geometry of MIOpen's ConvDirectNaiveConvFwd, shared by the ALMIOPEN-3242
// and ALMIOPEN-3776 workarounds below. Delete it with the last of the two.
// ----------------------------------------------------------------------------

namespace miopen_plugin::naive_conv_fwd
{

constexpr uint64_t BLOCK_SIZE = 256ULL;
constexpr uint64_t SPATIAL_TILING_GRID_LIMIT = 32ULL;

struct LaunchGeometry
{
    // Output elements that the work groups of one gridDim.x slice compute (`thread_length`).
    uint64_t threadLength = 0ULL;
    // gridDim.y: the work groups that share one slice.
    uint64_t spatialTiles = 1ULL;
};

// Product of factors >= 1 that saturates instead of wrapping.
inline uint64_t saturatingProduct(::std::initializer_list<uint64_t> factors)
{
    uint64_t product = 1ULL;
    for(const uint64_t factor : factors)
    {
        if(product > ::std::numeric_limits<uint64_t>::max() / factor)
        {
            return ::std::numeric_limits<uint64_t>::max();
        }
        product *= factor;
    }
    return product;
}

// Reproduces GetConv2DFWDSolution and GetConv3DFWDSolution in MIOpen's
// src/solver/conv/conv_direct_naive_conv.cpp. Expects the output tensor of a valid forward
// convolution (rank 3..5) and its group count (>= 1, dividing yDims[1]); returns the default
// geometry for anything else, an empty tensor included.
inline LaunchGeometry launchGeometry(const ::std::vector<int64_t>& yDims,
                                     const ::std::vector<int64_t>& yStrides,
                                     int64_t groups)
{
    if(yDims.size() != yStrides.size() || yDims.size() < 3 || yDims.size() > 5 || groups <= 0)
    {
        return {};
    }
    for(const int64_t d : yDims)
    {
        if(d <= 0)
        {
            return {};
        }
    }
    if(yDims[1] % groups != 0)
    {
        return {};
    }

    // Pad 1D (rank 3) to 2D (rank 4) exactly as miopen_utils::createPaddedTensor does.
    ::std::vector<int64_t> dims = yDims;
    ::std::vector<int64_t> strides = yStrides;
    if(dims.size() == 3)
    {
        const bool is1dChannelsLast = strides[1] < strides[2];
        dims.push_back(1);
        strides.push_back(is1dChannelsLast ? dims[1] : 1);
    }

    // MIOpen's TensorDescriptor::find_permutation sorts axes by (stride desc, extent desc,
    // index asc). Axis 1 (channel) lands last (NHWC / NDHWC) iff every spatial axis strictly
    // precedes it under that key.
    bool isChannelsLast = true;
    for(size_t s = 2; s < dims.size(); ++s)
    {
        if(strides[s] < strides[1] || (strides[s] == strides[1] && dims[s] <= dims[1]))
        {
            isChannelsLast = false;
            break;
        }
    }

    const auto n = static_cast<uint64_t>(dims[0]);
    const auto k = static_cast<uint64_t>(dims[1]);
    const auto g = static_cast<uint64_t>(groups);
    const bool is3d = dims.size() == 5;
    const auto depth = is3d ? static_cast<uint64_t>(dims[2]) : 1ULL;
    const auto height = static_cast<uint64_t>(dims[dims.size() - 2]);
    const auto width = static_cast<uint64_t>(dims[dims.size() - 1]);

    uint64_t gridSize = 0ULL;
    LaunchGeometry geometry;
    if(!isChannelsLast)
    {
        gridSize = saturatingProduct({n, k});
        geometry.threadLength = saturatingProduct({depth, height, width});
    }
    else if(is3d)
    {
        gridSize = saturatingProduct({n, g, depth});
        geometry.threadLength = saturatingProduct({height, width, k / g});
    }
    else
    {
        gridSize = saturatingProduct({n, height});
        geometry.threadLength = saturatingProduct({width, k});
    }

    if(gridSize < SPATIAL_TILING_GRID_LIMIT)
    {
        geometry.spatialTiles = (geometry.threadLength - 1ULL) / BLOCK_SIZE + 1ULL;
    }
    return geometry;
}

} // namespace miopen_plugin::naive_conv_fwd

// ----------------------------------------------------------------------------
// ALMIOPEN-3242 — the kernels of MIOpen's ConvDirectNaiveConvFwd
// (src/kernels/gpu_reference_kernel/naive_conv_fwd.cpp) walk one slice of the
// output with a signed 32-bit index: `for(tid = start; tid < thread_length;
// tid += 256 * gridDim.y)`. When thread_length, or the last index plus the step,
// exceeds INT32_MAX the index wraps negative, the loop goes on and the kernel
// accesses memory outside its tensors: a GPU memory fault that poisons the
// process on CDNA and a launch error on RDNA. Find 1.0 runs this solver on a
// cold cache, so the fault does not depend on the solver finally selected.
//
// The batch size is not part of thread_length, and tensors are addressed through
// size_t strides, so the element count of x or y alone is not a reason to
// decline (ROCM-37676).
//
// REJECT_IF_WORKAROUND_ALMIOPEN_3242(x, w, y) must only be invoked from a
// function returning bool after validateConvFwdIoTensors(x, w, y) succeeds.
//
// To remove after ALMIOPEN-3242 is fixed in MIOpen: delete this section, its call
// site in engines/plans/MiopenConvPlanBuilder.cpp, the ALMIOPEN-3242 tests in
// tests/common/TestWorkarounds.cpp and
// tests/engines/plans/TestMiopenConvPlanBuilder.cpp, and the plain forward size
// rule in docs/OperationSupport.md and
// projects/hipdnn/docs/user-guides/reference/miopen-plugin.rst.
// `git grep WORKAROUND_ALMIOPEN_3242` finds the code sites.
// ----------------------------------------------------------------------------

namespace miopen_plugin::workaround_almiopen_3242
{

inline bool threadIndexOverflows(const ::std::vector<int64_t>& yDims,
                                 const ::std::vector<int64_t>& yStrides,
                                 int64_t groups)
{
    constexpr auto MAX_INDEX = static_cast<uint64_t>(::std::numeric_limits<int32_t>::max());

    const auto geometry = naive_conv_fwd::launchGeometry(yDims, yStrides, groups);
    if(geometry.threadLength > MAX_INDEX)
    {
        return true;
    }
    // The index of the last element, threadLength - 1, still takes one step before the loop ends.
    const uint64_t step = naive_conv_fwd::BLOCK_SIZE * geometry.spatialTiles;
    return geometry.threadLength + step > MAX_INDEX + 1ULL;
}

} // namespace miopen_plugin::workaround_almiopen_3242

#define REJECT_IF_WORKAROUND_ALMIOPEN_3242(xTensor, wTensor, yTensor)                              \
    do                                                                                             \
    {                                                                                              \
        const int64_t almiopen_3242_wChannels = (*(wTensor).dims())[1];                            \
        if(almiopen_3242_wChannels > 0                                                             \
           && ::miopen_plugin::workaround_almiopen_3242::threadIndexOverflows(                     \
               {(yTensor).dims()->begin(), (yTensor).dims()->end()},                               \
               {(yTensor).strides()->begin(), (yTensor).strides()->end()},                         \
               (*(xTensor).dims())[1] / almiopen_3242_wChannels))                                  \
        {                                                                                          \
            HIPDNN_PLUGIN_LOG_INFO("Convolution forward declined: ConvDirectNaiveConvFwd's index " \
                                   "of one output slice exceeds INT32_MAX (ALMIOPEN-3242)");       \
            return false;                                                                          \
        }                                                                                          \
    } while(0)

// ----------------------------------------------------------------------------
// ALMIOPEN-3776 — MIOpen's ConvDirectNaiveConvFwd (GetConv2DFWDSolution and
// GetConv3DFWDSolution in src/solver/conv/conv_direct_naive_conv.cpp) enables
// spatial tiling along gridDim.y whenever grid_size < 32, setting
// g_wk[1] = ceil(thread_length / 256) with no upper bound. On gfx125* the
// hardware grid-Y limit is 65535 (and on gfx120*, 65536 — matching
// miopen::GetMaxWorkgroupsYZ in src/hipoc/hipoc_kernel.cpp). Exceeding 65535
// workgroups in Y on gfx1250 returns miopenStatusSuccess while writing nothing
// to the output buffer (silent zero output), even for tensors far below the
// ALMIOPEN-3242 limit (as small as 16,777,216 elements = 64 MiB FP32).
//
// REJECT_IF_WORKAROUND_ALMIOPEN_3776(handle, x, w, y) must only be invoked from
// a function returning bool after validateConvFwdIoTensors(x, w, y) succeeds.
// It computes the exact naive-conv spatial tile count first and only queries
// the device arch on the rare shapes that exceed 65535 tiles (zero HIP overhead
// on normal convolutions, and no effect on gfx9* or gfx11* where
// GetMaxWorkgroupsYZ is unbounded). Like ALMIOPEN-3449, this may also decline
// a shape on gfx125*/gfx120* that a warm-cached fast solver could serve, the
// cost of not modelling MIOpen's solver choice while Find 1.0 still executes
// ConvDirectNaiveConvFwd on a cold cache.
//
// To remove after ALMIOPEN-3776 is fixed in MIOpen: delete this section, its
// helper namespace and macro, the include and call site in
// engines/plans/MiopenConvPlanBuilder.cpp, the ALMIOPEN-3776 tests in
// tests/common/TestWorkarounds.cpp, and the gfx120*/gfx125* spatial-tiling
// note under Size in docs/OperationSupport.md and
// projects/hipdnn/docs/user-guides/reference/miopen-plugin.rst.
// `git grep WORKAROUND_ALMIOPEN_3776` finds the code sites.
// ----------------------------------------------------------------------------

namespace miopen_plugin::workaround_almiopen_3776
{

// Matches miopen::GetMaxWorkgroupsYZ (projects/miopen/src/hipoc/hipoc_kernel.cpp).
constexpr uint64_t MAX_WORKGROUPS_YZ_GFX125X = (1ULL << 16U) - 1ULL; // 65535
constexpr uint64_t MAX_WORKGROUPS_YZ_GFX120X = 1ULL << 16U; // 65536

inline uint64_t maxWorkgroupsYZForArch(::std::string_view arch)
{
    if(::hipdnn_plugin_sdk::archMatches(
           arch, "gfx125", ::hipdnn_plugin_sdk::ArchMatchMode::SUBSTRING))
    {
        return MAX_WORKGROUPS_YZ_GFX125X;
    }
    if(::hipdnn_plugin_sdk::archMatches(
           arch, "gfx120", ::hipdnn_plugin_sdk::ArchMatchMode::SUBSTRING))
    {
        return MAX_WORKGROUPS_YZ_GFX120X;
    }
    return ::std::numeric_limits<uint64_t>::max();
}

inline uint64_t naiveConvFwdSpatialTiles(const ::std::vector<int64_t>& yDims,
                                         const ::std::vector<int64_t>& yStrides,
                                         int64_t groups)
{
    return naive_conv_fwd::launchGeometry(yDims, yStrides, groups).spatialTiles;
}

inline bool declinesForArch(const ::std::vector<int64_t>& yDims,
                            const ::std::vector<int64_t>& yStrides,
                            int64_t groups,
                            ::std::string_view arch)
{
    const uint64_t maxY = maxWorkgroupsYZForArch(arch);
    return maxY != ::std::numeric_limits<uint64_t>::max()
           && naiveConvFwdSpatialTiles(yDims, yStrides, groups) > maxY;
}

} // namespace miopen_plugin::workaround_almiopen_3776

#define REJECT_IF_WORKAROUND_ALMIOPEN_3776(handle, xTensor, wTensor, yTensor)                      \
    do                                                                                             \
    {                                                                                              \
        if((xTensor).dims() != nullptr && (wTensor).dims() != nullptr                              \
           && (yTensor).dims() != nullptr && (yTensor).strides() != nullptr                        \
           && (xTensor).dims()->size() >= 2 && (wTensor).dims()->size() >= 2                       \
           && (*(wTensor).dims())[1] > 0 && (*(xTensor).dims())[1] > 0                             \
           && (*(xTensor).dims())[1] % (*(wTensor).dims())[1] == 0)                                \
        {                                                                                          \
            const ::std::vector<int64_t> almiopen_3776_yDims((yTensor).dims()->begin(),            \
                                                             (yTensor).dims()->end());             \
            const ::std::vector<int64_t> almiopen_3776_yStrides((yTensor).strides()->begin(),      \
                                                                (yTensor).strides()->end());       \
            const int64_t almiopen_3776_groups = (*(xTensor).dims())[1] / (*(wTensor).dims())[1];  \
            const uint64_t almiopen_3776_tiles                                                     \
                = ::miopen_plugin::workaround_almiopen_3776::naiveConvFwdSpatialTiles(             \
                    almiopen_3776_yDims, almiopen_3776_yStrides, almiopen_3776_groups);            \
            if(almiopen_3776_tiles                                                                 \
               > ::miopen_plugin::workaround_almiopen_3776::MAX_WORKGROUPS_YZ_GFX125X)             \
            {                                                                                      \
                try                                                                                \
                {                                                                                  \
                    const auto almiopen_3776_arch                                                  \
                        = ::hipdnn_plugin_sdk::getDeviceArch((handle).getStream());                \
                    if(almiopen_3776_tiles                                                         \
                       > ::miopen_plugin::workaround_almiopen_3776::maxWorkgroupsYZForArch(        \
                           almiopen_3776_arch))                                                    \
                    {                                                                              \
                        HIPDNN_PLUGIN_LOG_INFO(                                                    \
                            "Convolution forward declined on "                                     \
                            << almiopen_3776_arch << ": ConvDirectNaiveConvFwd spatial tiles ("    \
                            << almiopen_3776_tiles << ") exceed gridDim.y limit (ALMIOPEN-3776)"); \
                        return false;                                                              \
                    }                                                                              \
                }                                                                                  \
                catch(const ::std::exception& almiopen_3776_e)                                     \
                {                                                                                  \
                    HIPDNN_PLUGIN_LOG_INFO(                                                        \
                        "Arch query failed; treating as not-applicable (ALMIOPEN-3776): "          \
                        << almiopen_3776_e.what());                                                \
                    return false;                                                                  \
                }                                                                                  \
            }                                                                                      \
        }                                                                                          \
    } while(0)
