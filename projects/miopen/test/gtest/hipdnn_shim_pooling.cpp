// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

// Shim-surface tests for the forwarded pooling entry points. Every call that runs pooling goes
// through the public miopenPoolingForward and miopenPoolingBackward, and results are checked
// against a CPU reference written here, not against another MIOpen run. The one exception is
// the mixed-route tests, which call MIOpen's own PoolingDescriptor for the leg that must stay
// native, so a max-pool index written by one route is read by the other.
//
// The suites cover:
//   - each pooling mode, in 2-D and 3-D, in NCHW and NHWC, with overlapping, gapped, uneven and
//     asymmetric windows, in FP32, FP16 and BFP16 (Fwd and Bwd suites);
//   - the max-pool index round trip for every index type and index mode, and the mixed routes;
//   - MIOpen's own statuses and their order, which both modes must return (Status);
//   - the problems the forwarded path declines while MIOpen serves them, with the reason
//     (Declined). Natively these are served, so each one is a recorded divergence;
//   - one plan-key case per key field (PlanKey).
//
// Not covered, because MIOpen has no status to compare with: a null alpha, beta, x, y, dy, dx or
// workspace, a pooling descriptor of another rank than the tensors (MIOpen does not check it:
// a smaller one is read out of bounds and a larger one is read in bounds, so a call that means
// something else would be served), and a window or stride below 1. Those return BadParm from
// the forwarded path only (WrapperOnly).

#include "hipdnn_shim_helpers.hpp"

#include <miopen/errors.hpp>
#include <miopen/pooling.hpp>

#include <cmath>
#include <algorithm>
#include <array>
#include <cfloat>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace hs = hipdnn_shim_test;

// As in tensor_api.cpp: an out-of-range enum value is formally undefined behavior, so it is built
// only where UBSan's enum check cannot be on (builds with NDEBUG), and the cases are skipped
// elsewhere.
#if(defined(__clang__) || defined(__GNUG__)) && !defined(NDEBUG)
#define POOL_USE_OUT_OF_RANGE_ENUM 0
#else
#define POOL_USE_OUT_OF_RANGE_ENUM 1
#endif

namespace {

// ---------------------------------------------------------------------------
// Problems

struct PoolCase
{
    std::string name;
    miopenPoolingMode_t mode = miopenPoolingMax;
    // N, C, then the spatial dimensions.
    std::vector<std::size_t> dims;
    std::vector<int> window;
    std::vector<int> pads;
    std::vector<int> strides;
    bool channelsLast = false;
};

miopenTensorLayout_t LayoutOf(const PoolCase& c)
{
    if(c.dims.size() == 4)
        return c.channelsLast ? miopenTensorNHWC : miopenTensorNCHW;
    return c.channelsLast ? miopenTensorNDHWC : miopenTensorNCDHW;
}

struct Geometry
{
    const char* name;
    std::vector<std::size_t> dims;
    std::vector<int> window;
    std::vector<int> pads;
    std::vector<int> strides;
};

// Every pad is below its window, which max pooling needs to be served. The output of "uneven" and
// "remainder" leaves input unread, and "gapped" skips input between windows.
std::vector<Geometry> Geometries()
{
    // clang-format off
    return {
        {"k2s2",            {2, 3, 8, 8},    {2, 2},    {0, 0},    {2, 2}},
        {"k3s1p1_overlap",  {2, 3, 7, 7},    {3, 3},    {1, 1},    {1, 1}},
        {"k3s2p1_uneven",   {2, 3, 9, 9},    {3, 3},    {1, 1},    {2, 2}},
        {"k2s3_gapped",     {2, 2, 10, 10},  {2, 2},    {0, 0},    {3, 3}},
        {"k3x2_s2x1_p1x0",  {2, 3, 8, 9},    {3, 2},    {1, 0},    {2, 1}},
        {"k3s2_remainder",  {2, 3, 8, 8},    {3, 3},    {0, 0},    {2, 2}},
        {"d_k2s2",          {2, 2, 4, 6, 6}, {2, 2, 2}, {0, 0, 0}, {2, 2, 2}},
        {"d_k3s1p1",        {1, 2, 5, 5, 5}, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}},
        {"d_asym",          {2, 2, 4, 7, 7}, {2, 3, 3}, {0, 1, 1}, {1, 2, 2}},
    };
    // clang-format on
}

const char* ModeName(miopenPoolingMode_t mode)
{
    if(mode == miopenPoolingMax)
        return "max";
    if(mode == miopenPoolingAverage)
        return "avg";
    return "avgincl";
}

PoolCase MakeCase(const Geometry& g, miopenPoolingMode_t mode, bool channelsLast)
{
    PoolCase c;
    c.mode         = mode;
    c.dims         = g.dims;
    c.window       = g.window;
    c.pads         = g.pads;
    c.strides      = g.strides;
    c.channelsLast = channelsLast;
    c.name         = std::string(ModeName(mode)) + "_" + g.name + (channelsLast ? "_cl" : "_cf");
    return c;
}

std::vector<PoolCase> AllCases(bool includeMaxChannelsLast = true)
{
    std::vector<PoolCase> cases;
    for(const auto mode : {miopenPoolingMax, miopenPoolingAverage, miopenPoolingAverageInclusive})
    {
        for(const auto& g : Geometries())
        {
            for(const bool channelsLast : {false, true})
            {
                if(mode == miopenPoolingMax && channelsLast && !includeMaxChannelsLast)
                    continue;
                cases.push_back(MakeCase(g, mode, channelsLast));
            }
        }
    }
    return cases;
}

PoolCase SmallCase(miopenPoolingMode_t mode = miopenPoolingMax, bool channelsLast = false)
{
    return MakeCase(Geometries().front(), mode, channelsLast);
}

PoolCase SmallCase3D(miopenPoolingMode_t mode = miopenPoolingMax)
{
    return MakeCase(Geometries()[6], mode, false);
}

std::string CaseName(const testing::TestParamInfo<PoolCase>& info) { return info.param.name; }

std::size_t IndexWidth(miopenIndexType_t type)
{
    switch(type)
    {
    case miopenIndexUint8: return 1;
    case miopenIndexUint16: return 2;
    case miopenIndexUint32: return 4;
    case miopenIndexUint64: return 8;
    }
    return 0;
}

const char* IndexName(miopenIndexType_t type)
{
    switch(type)
    {
    case miopenIndexUint8: return "u8";
    case miopenIndexUint16: return "u16";
    case miopenIndexUint32: return "u32";
    case miopenIndexUint64: return "u64";
    }
    return "unknown";
}

constexpr std::array<miopenIndexType_t, 4> kIndexTypes = {
    miopenIndexUint8, miopenIndexUint16, miopenIndexUint32, miopenIndexUint64};

// ---------------------------------------------------------------------------
// CPU reference. Index values are image positions, row-major over the spatial dimensions, -1
// for a window that has no maximum. Both are in the logical (n, c, spatial) order of the output.

using Triple = std::array<std::int64_t, 3>;

Triple SpatialDims(const std::vector<std::size_t>& dims)
{
    if(dims.size() == 4)
        return {1, static_cast<std::int64_t>(dims[2]), static_cast<std::int64_t>(dims[3])};
    return {static_cast<std::int64_t>(dims[2]),
            static_cast<std::int64_t>(dims[3]),
            static_cast<std::int64_t>(dims[4])};
}

Triple SpatialParams(const std::vector<int>& values, int fill)
{
    if(values.size() == 2)
        return {fill, values[0], values[1]};
    return {values[0], values[1], values[2]};
}

template <class Tensor>
auto& At(Tensor& t, std::int64_t n, std::int64_t c, std::int64_t d, std::int64_t h, std::int64_t w)
{
    if(t.desc.GetNumDims() == 4)
        return t(n, c, h, w);
    return t(n, c, d, h, w);
}

// Visits every output element in logical order with its window clipped to the input, and the
// element count the average divides by in each of its two modes.
struct Window
{
    std::int64_t n, c, od, oh, ow;
    std::vector<std::array<std::int64_t, 3>> taps; // the in-bounds input positions
};

template <class T, class Visit>
void ForEachWindow(const PoolCase& c, const tensor<T>& x, const tensor<T>& y, Visit visit)
{
    const Triple in  = SpatialDims(x.desc.GetLengths());
    const Triple out = SpatialDims(y.desc.GetLengths());
    const Triple k   = SpatialParams(c.window, 1);
    const Triple p   = SpatialParams(c.pads, 0);
    const Triple s   = SpatialParams(c.strides, 1);
    const auto n     = static_cast<std::int64_t>(x.desc.GetLengths()[0]);
    const auto ch    = static_cast<std::int64_t>(x.desc.GetLengths()[1]);

    for(std::int64_t b = 0; b < n; ++b)
        for(std::int64_t o = 0; o < ch; ++o)
            for(std::int64_t od = 0; od < out[0]; ++od)
                for(std::int64_t oh = 0; oh < out[1]; ++oh)
                    for(std::int64_t ow = 0; ow < out[2]; ++ow)
                    {
                        Window w{b, o, od, oh, ow, {}};
                        for(std::int64_t kd = 0; kd < k[0]; ++kd)
                            for(std::int64_t kh = 0; kh < k[1]; ++kh)
                                for(std::int64_t kw = 0; kw < k[2]; ++kw)
                                {
                                    const std::int64_t id = od * s[0] - p[0] + kd;
                                    const std::int64_t ih = oh * s[1] - p[1] + kh;
                                    const std::int64_t iw = ow * s[2] - p[2] + kw;
                                    if(id < 0 || id >= in[0] || ih < 0 || ih >= in[1] || iw < 0 ||
                                       iw >= in[2])
                                        continue;
                                    w.taps.push_back({id, ih, iw});
                                }
                        visit(w);
                    }
}

std::int64_t Divisor(const PoolCase& c, const Window& w)
{
    if(c.mode == miopenPoolingAverageInclusive)
    {
        std::int64_t volume = 1;
        for(const int k : c.window)
            volume *= k;
        return volume;
    }
    return std::max<std::int64_t>(1, static_cast<std::int64_t>(w.taps.size()));
}

template <class T>
void CpuPoolingForward(const PoolCase& c,
                       const tensor<T>& x,
                       tensor<T>& y,
                       std::vector<std::int64_t>* index)
{
    const Triple in = SpatialDims(x.desc.GetLengths());
    if(index != nullptr)
        index->clear();
    ForEachWindow(c, x, y, [&](const Window& w) {
        float best         = -FLT_MAX;
        std::int64_t where = -1;
        float sum          = 0.0f;
        for(const auto& tap : w.taps)
        {
            const float v = static_cast<float>(At(x, w.n, w.c, tap[0], tap[1], tap[2]));
            if(v > best)
            {
                best  = v;
                where = (tap[0] * in[1] + tap[1]) * in[2] + tap[2];
            }
            sum += v;
        }
        const float result =
            c.mode == miopenPoolingMax ? best : sum / static_cast<float>(Divisor(c, w));
        At(y, w.n, w.c, w.od, w.oh, w.ow) = static_cast<T>(result);
        if(index != nullptr)
            index->push_back(where);
    });
}

// `x` supplies the shape only. `index` is what CpuPoolingForward returned.
template <class T>
void CpuPoolingBackward(const PoolCase& c,
                        const tensor<T>& x,
                        const tensor<T>& dy,
                        const std::vector<std::int64_t>& index,
                        tensor<T>& dx)
{
    const Triple in          = SpatialDims(x.desc.GetLengths());
    const std::int64_t plane = in[0] * in[1] * in[2];
    const auto n             = static_cast<std::int64_t>(x.desc.GetLengths()[0]);
    const auto ch            = static_cast<std::int64_t>(x.desc.GetLengths()[1]);
    std::vector<float> acc(static_cast<std::size_t>(n * ch * plane), 0.0f);

    std::size_t flat = 0;
    ForEachWindow(c, x, dy, [&](const Window& w) {
        const float g   = static_cast<float>(At(dy, w.n, w.c, w.od, w.oh, w.ow));
        const auto base = static_cast<std::size_t>((w.n * ch + w.c) * plane);
        if(c.mode == miopenPoolingMax)
        {
            if(index[flat] >= 0)
                acc[base + static_cast<std::size_t>(index[flat])] += g;
        }
        else
        {
            const float share = g / static_cast<float>(Divisor(c, w));
            for(const auto& tap : w.taps)
                acc[base + static_cast<std::size_t>((tap[0] * in[1] + tap[1]) * in[2] + tap[2])] +=
                    share;
        }
        ++flat;
    });

    for(std::int64_t b = 0; b < n; ++b)
        for(std::int64_t o = 0; o < ch; ++o)
            for(std::int64_t d = 0; d < in[0]; ++d)
                for(std::int64_t h = 0; h < in[1]; ++h)
                    for(std::int64_t v = 0; v < in[2]; ++v)
                        At(dx, b, o, d, h, v) = static_cast<T>(acc[static_cast<std::size_t>(
                            (b * ch + o) * plane + (d * in[1] + h) * in[2] + v)]);
}

// MIOpen's mask index: where each window's maximum sits inside the window, (kd * Kh + kh) * Kw +
// kw, in the logical order of the output. A window with no maximum would store 0, but every
// window these cases use has an element in bounds, and the input holds only non-negative values.
template <class T>
std::vector<std::int64_t> CpuMaskIndex(const PoolCase& c, const tensor<T>& x, const tensor<T>& y)
{
    const Triple k = SpatialParams(c.window, 1);
    const Triple p = SpatialParams(c.pads, 0);
    const Triple s = SpatialParams(c.strides, 1);
    std::vector<std::int64_t> index;
    ForEachWindow(c, x, y, [&](const Window& w) {
        float best         = -FLT_MAX;
        std::int64_t where = 0;
        for(const auto& tap : w.taps)
        {
            const float v = static_cast<float>(At(x, w.n, w.c, tap[0], tap[1], tap[2]));
            if(v > best)
            {
                best                  = v;
                const std::int64_t kd = tap[0] - (w.od * s[0] - p[0]);
                const std::int64_t kh = tap[1] - (w.oh * s[1] - p[1]);
                const std::int64_t kw = tap[2] - (w.ow * s[2] - p[2]);
                where                 = (kd * k[1] + kh) * k[2] + kw;
            }
        }
        index.push_back(where);
    });
    return index;
}

// ---------------------------------------------------------------------------
// The problem on the GPU

enum class Route
{
    Public, // miopenPoolingForward and Backward: forwarded when forwarding is on
    Native, // MIOpen's own PoolingDescriptor, whatever the forwarding mode
};

using OwnedPooling = hs::Owned<miopenPoolingDescriptor_t, miopenDestroyPoolingDescriptor>;

template <class T>
struct PoolData
{
    PoolCase c;
    miopenIndexType_t indexType            = miopenIndexUint8;
    miopenPoolingWorkspaceIndexMode_t mode = miopenPoolingWorkspaceIndexMask;
    OwnedPooling pool;
    tensor<T> x, y, dy, dx;
    miopen::Allocator::ManageDataPtr x_dev, y_dev, dy_dev, dx_dev;
    Workspace ws;

    // The size MIOpen asks for y's current layout, which a transposing solver needs even for
    // average pooling.
    void ResizeWorkspace()
    {
        std::size_t bytes = 0;
        ASSERT_EQ(miopenPoolingGetWorkSpaceSizeV2(pool.handle, &y.desc, &bytes),
                  miopenStatusSuccess);
        ws.resize(bytes);
    }

    // `x_strides` and `y_dims` replace the packed x and the output MIOpen derives, for the
    // problems that need a tensor of another layout or shape.
    void Init(const PoolCase& problem,
              miopenIndexType_t index_type,
              miopenPoolingWorkspaceIndexMode_t index_mode,
              const std::vector<std::size_t>& x_strides = {},
              const std::vector<std::size_t>& y_dims    = {})
    {
        c         = problem;
        indexType = index_type;
        mode      = index_mode;
        ASSERT_EQ(miopenCreatePoolingDescriptor(&pool.handle), miopenStatusSuccess);
        ASSERT_EQ(miopenSetNdPoolingDescriptor(pool.handle,
                                               c.mode,
                                               static_cast<int>(c.window.size()),
                                               c.window.data(),
                                               c.pads.data(),
                                               c.strides.data()),
                  miopenStatusSuccess);
        // Setting the shape resets both, so they come after it.
        ASSERT_EQ(miopenSetPoolingIndexType(pool.handle, index_type), miopenStatusSuccess);
        ASSERT_EQ(miopenSetPoolingWorkSpaceIndexMode(pool.handle, index_mode), miopenStatusSuccess);

        x = hs::MakeFilled<T>(LayoutOf(c), c.dims, x_strides, 17);

        std::vector<std::size_t> out_dims = y_dims;
        if(out_dims.empty())
        {
            std::vector<int> out(c.dims.size());
            ASSERT_EQ(miopenGetPoolingNdForwardOutputDim(
                          pool.handle, &x.desc, static_cast<int>(out.size()), out.data()),
                      miopenStatusSuccess);
            out_dims.assign(out.begin(), out.end());
        }
        y  = tensor<T>{LayoutOf(c), out_dims};
        dy = hs::MakeFilled<T>(LayoutOf(c), out_dims, {}, 17);
        dx = tensor<T>{LayoutOf(c), c.dims};

        ASSERT_NO_FATAL_FAILURE(ResizeWorkspace());

        auto&& handle = get_handle();
        x_dev         = handle.Write(x.data);
        dy_dev        = handle.Write(dy.data);
        Reset();
    }

    // Fills what a call writes with values no result has, so a call that writes nothing fails.
    void Reset()
    {
        auto&& handle = get_handle();
        std::fill(y.data.begin(), y.data.end(), static_cast<T>(777.0f));
        std::fill(dx.data.begin(), dx.data.end(), static_cast<T>(123.0f));
        y_dev  = handle.Write(y.data);
        dx_dev = handle.Write(dx.data);
        if(ws.size() > 0)
            ASSERT_EQ(hipMemset(ws.ptr(), 0x5a, ws.size()), hipSuccess);
    }

    hs::CallResult Forward(Route route, bool do_backward)
    {
        return Forward(route, do_backward, ws.ptr(), ws.size());
    }

    // The workspace and its size as the caller passes them, which need not be `ws`.
    hs::CallResult
    Forward(Route route, bool do_backward, void* workspace, std::size_t workspace_size)
    {
        auto&& handle             = get_handle();
        miopenHandle_t handle_ptr = &handle;
        const auto result         = hs::CaptureCall([&] {
            if(route == Route::Public)
                return miopenPoolingForward(handle_ptr,
                                            pool.handle,
                                            &hs::kOne,
                                            &x.desc,
                                            x_dev.get(),
                                            &hs::kZero,
                                            &y.desc,
                                            y_dev.get(),
                                            do_backward,
                                            workspace,
                                            workspace_size);
            return miopen::try_([&] {
                miopen::deref(pool.handle)
                    .Forward(handle,
                             &hs::kOne,
                             x.desc,
                             x_dev.get(),
                             &hs::kZero,
                             y.desc,
                             y_dev.get(),
                             do_backward,
                             workspace,
                             workspace_size);
            });
        });
        handle.Finish();
        y.data = handle.Read<T>(y_dev, y.data.size());
        return result;
    }

    hs::CallResult Backward(Route route) { return Backward(route, ws.ptr(), false); }

    // `null_y_and_x` passes null for y and x, which MIOpen's backward never reads.
    hs::CallResult Backward(Route route, void* workspace, bool null_y_and_x)
    {
        auto&& handle             = get_handle();
        miopenHandle_t handle_ptr = &handle;
        const void* y_data        = null_y_and_x ? nullptr : y_dev.get();
        const void* x_data        = null_y_and_x ? nullptr : x_dev.get();
        const auto result         = hs::CaptureCall([&] {
            if(route == Route::Public)
                return miopenPoolingBackward(handle_ptr,
                                             pool.handle,
                                             &hs::kOne,
                                             &y.desc,
                                             y_data,
                                             &dy.desc,
                                             dy_dev.get(),
                                             &x.desc,
                                             x_data,
                                             &hs::kZero,
                                             &dx.desc,
                                             dx_dev.get(),
                                             workspace);
            return miopen::try_([&] {
                miopen::deref(pool.handle)
                    .Backward(handle,
                              &hs::kOne,
                              y.desc,
                              y_data,
                              dy.desc,
                              dy_dev.get(),
                              x.desc,
                              x_data,
                              &hs::kZero,
                              dx.desc,
                              dx_dev.get(),
                              workspace);
            });
        });
        handle.Finish();
        dx.data = handle.Read<T>(dx_dev, dx.data.size());
        return result;
    }

    // The workspace as the index entries of the descriptor's type, widened to 64 bits.
    std::vector<std::uint64_t> Index(std::size_t count) const
    {
        const std::size_t width = IndexWidth(indexType);
        const auto bytes        = ws.template Read<std::vector<std::uint8_t>>();
        std::vector<std::uint64_t> index(count, 0);
        for(std::size_t i = 0; i < count && (i + 1) * width <= bytes.size(); ++i)
            std::memcpy(&index[i], bytes.data() + i * width, width);
        return index;
    }
};

// Max pooling's results are copies of input values, so they match bit for bit.
template <class T>
void ExpectSameValues(const tensor<T>& expected, const tensor<T>& got, const char* what)
{
    ASSERT_EQ(expected.data.size(), got.data.size()) << what;
    for(std::size_t i = 0; i < expected.data.size(); ++i)
    {
        ASSERT_EQ(static_cast<float>(expected.data[i]), static_cast<float>(got.data[i]))
            << what << " differs at element " << i;
    }
}

void ExpectIndexMatches(const std::vector<std::int64_t>& expected,
                        const std::vector<std::uint64_t>& got,
                        const char* what)
{
    ASSERT_EQ(expected.size(), got.size()) << what;
    for(std::size_t i = 0; i < expected.size(); ++i)
    {
        ASSERT_EQ(static_cast<std::uint64_t>(expected[i]), got[i])
            << what << " differs at element " << i;
    }
}

template <class T>
void CheckResult(const PoolCase& c,
                 const tensor<T>& expected,
                 const tensor<T>& got,
                 const char* what)
{
    if(c.mode == miopenPoolingMax)
        ASSERT_NO_FATAL_FAILURE(ExpectSameValues(expected, got, what));
    else
        hs::CheckWithinTolerance(expected, got, what);
}

// Forward without an index, then with one when the layout allows it, against the CPU reference.
template <class T>
void CheckForward(const PoolCase& c,
                  bool with_index        = false,
                  miopenIndexType_t type = miopenIndexUint32,
                  Route route            = Route::Public)
{
    PoolData<T> d;
    ASSERT_NO_FATAL_FAILURE(d.Init(c, type, miopenPoolingWorkspaceIndexImage));
    const bool index = with_index && c.mode == miopenPoolingMax;
    const auto call  = d.Forward(route, index);
    ASSERT_EQ(call.status, miopenStatusSuccess) << call.message << '\n' << call.logged;

    tensor<T> reference{d.y.desc};
    std::vector<std::int64_t> reference_index;
    CpuPoolingForward(c, d.x, reference, &reference_index);
    ASSERT_NO_FATAL_FAILURE(CheckResult(c, reference, d.y, "pooling result"));
    if(index)
        ASSERT_NO_FATAL_FAILURE(ExpectIndexMatches(
            reference_index, d.Index(reference_index.size()), "max pooling index"));
}

// Forward with an index where max pooling needs one, then backward, against the CPU reference.
template <class T>
void CheckRoundTrip(const PoolCase& c,
                    miopenIndexType_t type = miopenIndexUint32,
                    Route forward          = Route::Public,
                    Route backward         = Route::Public)
{
    PoolData<T> d;
    ASSERT_NO_FATAL_FAILURE(d.Init(c, type, miopenPoolingWorkspaceIndexImage));
    const bool index = c.mode == miopenPoolingMax;
    const auto fwd   = d.Forward(forward, index);
    ASSERT_EQ(fwd.status, miopenStatusSuccess) << fwd.message << '\n' << fwd.logged;
    const auto bwd = d.Backward(backward);
    ASSERT_EQ(bwd.status, miopenStatusSuccess) << bwd.message << '\n' << bwd.logged;

    tensor<T> reference_y{d.y.desc};
    std::vector<std::int64_t> reference_index;
    CpuPoolingForward(c, d.x, reference_y, &reference_index);
    ASSERT_NO_FATAL_FAILURE(CheckResult(c, reference_y, d.y, "pooling result"));

    tensor<T> reference_dx{d.dx.desc};
    CpuPoolingBackward(c, d.x, d.dy, reference_index, reference_dx);
    ASSERT_NO_FATAL_FAILURE(CheckResult(c, reference_dx, d.dx, "pooling gradient"));
}

// ---------------------------------------------------------------------------
// Correctness over the geometry catalog

template <class T>
void RunForwardSuite(const PoolCase& c)
{
    ASSERT_NO_FATAL_FAILURE(CheckForward<T>(c));
    // The index is forwarded for NCHW and NCDHW only, so NHWC max pooling is in Declined.
    if(c.mode != miopenPoolingMax || c.channelsLast)
        return;

    // Every catalog image has fewer than 2^31 positions per plane, so the index always fits.
    SCOPED_TRACE(IndexName(miopenIndexUint32));
    PoolData<T> d;
    ASSERT_NO_FATAL_FAILURE(d.Init(c, miopenIndexUint32, miopenPoolingWorkspaceIndexImage));
    const auto call = d.Forward(Route::Public, true);
    ASSERT_EQ(call.status, miopenStatusSuccess) << call.message << '\n' << call.logged;
    ASSERT_NO_FATAL_FAILURE(CheckForward<T>(c, true, miopenIndexUint32));

    // Max pooling copies values, so both modes must write the same bits.
    hs::OutputHash hash;
    hash.Add(d.y.data);
    hash.Add(d.Index(static_cast<std::size_t>(d.y.desc.GetElementSize())));
    hs::RecordOutputHash(hash);
}

template <class T>
void RunBackwardSuite(const PoolCase& c)
{
    ASSERT_NO_FATAL_FAILURE(CheckRoundTrip<T>(c, miopenIndexUint32));
}

struct GPU_HipdnnShimPoolFwd_FP32 : testing::TestWithParam<PoolCase>
{
};
struct GPU_HipdnnShimPoolFwd_FP16 : testing::TestWithParam<PoolCase>
{
};
struct GPU_HipdnnShimPoolFwd_BFP16 : testing::TestWithParam<PoolCase>
{
};
struct GPU_HipdnnShimPoolBwd_FP32 : testing::TestWithParam<PoolCase>
{
};
struct GPU_HipdnnShimPoolBwd_FP16 : testing::TestWithParam<PoolCase>
{
};
struct GPU_HipdnnShimPoolBwd_BFP16 : testing::TestWithParam<PoolCase>
{
};

} // namespace

TEST_P(GPU_HipdnnShimPoolFwd_FP32, MatchesCpuReference) { RunForwardSuite<float>(GetParam()); }
TEST_P(GPU_HipdnnShimPoolFwd_FP16, MatchesCpuReference)
{
    RunForwardSuite<half_float::half>(GetParam());
}
TEST_P(GPU_HipdnnShimPoolFwd_BFP16, MatchesCpuReference) { RunForwardSuite<bfloat16>(GetParam()); }
TEST_P(GPU_HipdnnShimPoolBwd_FP32, MatchesCpuReference) { RunBackwardSuite<float>(GetParam()); }
TEST_P(GPU_HipdnnShimPoolBwd_FP16, MatchesCpuReference)
{
    RunBackwardSuite<half_float::half>(GetParam());
}
TEST_P(GPU_HipdnnShimPoolBwd_BFP16, MatchesCpuReference) { RunBackwardSuite<bfloat16>(GetParam()); }

// Max pooling backward needs the index, which is declined for NHWC, so those cases are in
// Declined.
INSTANTIATE_TEST_SUITE_P(Full, GPU_HipdnnShimPoolFwd_FP32, testing::ValuesIn(AllCases()), CaseName);
INSTANTIATE_TEST_SUITE_P(Full, GPU_HipdnnShimPoolFwd_FP16, testing::ValuesIn(AllCases()), CaseName);
INSTANTIATE_TEST_SUITE_P(Full,
                         GPU_HipdnnShimPoolFwd_BFP16,
                         testing::ValuesIn(AllCases()),
                         CaseName);
INSTANTIATE_TEST_SUITE_P(Full,
                         GPU_HipdnnShimPoolBwd_FP32,
                         testing::ValuesIn(AllCases(false)),
                         CaseName);
INSTANTIATE_TEST_SUITE_P(Full,
                         GPU_HipdnnShimPoolBwd_FP16,
                         testing::ValuesIn(AllCases(false)),
                         CaseName);
INSTANTIATE_TEST_SUITE_P(Full,
                         GPU_HipdnnShimPoolBwd_BFP16,
                         testing::ValuesIn(AllCases(false)),
                         CaseName);

// ---------------------------------------------------------------------------
// The index round trip: every index type and index mode, 2-D and 3-D. Image mode with a Uint32
// index is served on NCHW, and mask mode, Uint8, Uint16 and Uint64 are declined, so the outcome
// is recorded rather than required. A served case must match the CPU reference.

namespace {

struct RoundTripOutcome
{
    bool served           = false;
    miopenStatus_t status = miopenStatusSuccess;
};

RoundTripOutcome
RoundTrip(const PoolCase& c, miopenIndexType_t type, miopenPoolingWorkspaceIndexMode_t mode)
{
    RoundTripOutcome outcome;
    PoolData<float> d;
    d.Init(c, type, mode);
    if(testing::Test::HasFatalFailure())
        return outcome;
    const auto fwd = d.Forward(Route::Public, true);
    outcome.status = fwd.status;
    if(fwd.status != miopenStatusSuccess)
        return outcome;
    const auto bwd = d.Backward(Route::Public);
    outcome.status = bwd.status;
    if(bwd.status != miopenStatusSuccess)
        return outcome;

    tensor<float> reference_y{d.y.desc};
    std::vector<std::int64_t> reference_index;
    CpuPoolingForward(c, d.x, reference_y, &reference_index);
    EXPECT_NO_FATAL_FAILURE(ExpectSameValues(reference_y, d.y, "pooling result"));
    tensor<float> reference_dx{d.dx.desc};
    CpuPoolingBackward(c, d.x, d.dy, reference_index, reference_dx);
    EXPECT_NO_FATAL_FAILURE(ExpectSameValues(reference_dx, d.dx, "pooling gradient"));
    outcome.served = true;
    return outcome;
}

} // namespace

TEST(GPU_HipdnnShimPoolIndex_FP32, RoundTripMatchesCpuReference)
{
    const struct
    {
        const char* name;
        PoolCase problem;
    } problems[] = {{"2d", SmallCase()}, {"3d", SmallCase3D()}};

    for(const auto& [dim_name, problem] : problems)
    {
        for(const auto mode : {miopenPoolingWorkspaceIndexMask, miopenPoolingWorkspaceIndexImage})
        {
            for(const auto type : kIndexTypes)
            {
                // MIOpen has no 3-D backward for a mask index, so there is no native result
                // to compare with.
                if(problem.dims.size() == 5 && mode == miopenPoolingWorkspaceIndexMask)
                    continue;
                const std::string name =
                    std::string(dim_name) + "-" +
                    (mode == miopenPoolingWorkspaceIndexMask ? "mask" : "image") + "-" +
                    IndexName(type);
                SCOPED_TRACE(name);
                const auto outcome = RoundTrip(problem, type, mode);
                // Both modes serve what MIOpen serves; the forwarded path serves the image-mode
                // Uint32 cases, and declines the rest with UnsupportedOp.
                const bool forwardable =
                    mode == miopenPoolingWorkspaceIndexImage && type == miopenIndexUint32;
                if(hs::ForwardingEnabled() && !forwardable)
                    EXPECT_EQ(outcome.status, miopenStatusUnsupportedOp);
                else
                    EXPECT_EQ(outcome.status, miopenStatusSuccess);
                hs::RecordServed("round_trip_" + name, outcome.served);
            }
        }
    }
}

// A max-pool index written by one route and read by the other, for the type the forwarded path
// serves. When forwarding is off both routes are MIOpen's, so the cases still hold.
TEST(GPU_HipdnnShimPoolIndex_FP32, MixedRoutesMatchCpuReference)
{
    for(const auto& problem : {SmallCase(), SmallCase3D()})
    {
        SCOPED_TRACE(problem.dims.size() == 4 ? "2d" : "3d");
        {
            SCOPED_TRACE("forwarded forward, native backward");
            ASSERT_NO_FATAL_FAILURE(
                CheckRoundTrip<float>(problem, miopenIndexUint32, Route::Public, Route::Native));
        }
        {
            SCOPED_TRACE("native forward, forwarded backward");
            ASSERT_NO_FATAL_FAILURE(
                CheckRoundTrip<float>(problem, miopenIndexUint32, Route::Native, Route::Public));
        }
    }
}

// Mask mode, the 2-D default, is the one index format MIOpen serves and the forwarded path does
// not (K1). This pins what MIOpen writes, so that serving it later has a format to match. It
// calls MIOpen's own descriptor, so it runs the same in both modes. MIOpen has no 3-D backward
// for a mask index, so 3-D checks the forward index only.
TEST(GPU_HipdnnShimPoolIndex_FP32, NativeMaskIndexMatchesCpuReference)
{
    for(const auto& problem : {SmallCase(), SmallCase3D()})
    {
        const bool is_2d = problem.dims.size() == 4;
        for(const auto type : {miopenIndexUint8, miopenIndexUint32})
        {
            SCOPED_TRACE(std::string(is_2d ? "2d-" : "3d-") + IndexName(type));
            PoolData<float> d;
            ASSERT_NO_FATAL_FAILURE(d.Init(problem, type, miopenPoolingWorkspaceIndexMask));
            const auto fwd = d.Forward(Route::Native, true);
            ASSERT_EQ(fwd.status, miopenStatusSuccess) << fwd.message << '\n' << fwd.logged;

            tensor<float> reference_y{d.y.desc};
            std::vector<std::int64_t> image_index;
            CpuPoolingForward(problem, d.x, reference_y, &image_index);
            ASSERT_NO_FATAL_FAILURE(ExpectSameValues(reference_y, d.y, "pooling result"));
            ASSERT_NO_FATAL_FAILURE(ExpectIndexMatches(CpuMaskIndex(problem, d.x, reference_y),
                                                       d.Index(image_index.size()),
                                                       "mask index"));
            if(!is_2d)
                continue;

            // Backward reads the mask index, and the gradient is the same as in image mode.
            const auto bwd = d.Backward(Route::Native);
            ASSERT_EQ(bwd.status, miopenStatusSuccess) << bwd.message << '\n' << bwd.logged;
            tensor<float> reference_dx{d.dx.desc};
            CpuPoolingBackward(problem, d.x, d.dy, image_index, reference_dx);
            ASSERT_NO_FATAL_FAILURE(ExpectSameValues(reference_dx, d.dx, "pooling gradient"));
        }
    }
}

// A declined call must leave y, dx and the workspace as they were: a native backward that read a
// workspace the forwarded call had half written would add gradients to the wrong pixels. Init
// fills each with a value no result has.
TEST(GPU_HipdnnShimPoolDeclined_FP32, DeclinedMaskCallWritesNothing)
{
    if(!hs::ForwardingEnabled())
        return;

    PoolData<float> d;
    ASSERT_NO_FATAL_FAILURE(d.Init(SmallCase(), miopenIndexUint8, miopenPoolingWorkspaceIndexMask));

    hs::ExpectDeclinedBecause(d.Forward(Route::Public, true), "mask mode");
    for(const float value : d.y.data)
        ASSERT_EQ(value, 777.0f) << "a declined forward wrote y";
    for(const auto byte : d.ws.template Read<std::vector<std::uint8_t>>())
        ASSERT_EQ(byte, 0x5a) << "a declined forward wrote the workspace";

    hs::ExpectDeclinedBecause(d.Backward(Route::Public), "mask mode");
    for(const float value : d.dx.data)
        ASSERT_EQ(value, 123.0f) << "a declined backward wrote dx";
    for(const auto byte : d.ws.template Read<std::vector<std::uint8_t>>())
        ASSERT_EQ(byte, 0x5a) << "a declined backward wrote the workspace";
}

// ---------------------------------------------------------------------------
// Statuses MIOpen returns, in MIOpen's order. Every problem here is one MIOpen fails, and each
// pair of problems fails two checks, so the expected status shows which check ran first.

namespace {

struct RawCall
{
    // Forward: x, y; both as float unless `type` says otherwise.
    template <class T>
    static hs::CallResult Forward(miopenPoolingDescriptor_t pool,
                                  tensor<T>& x,
                                  tensor<T>& y,
                                  const void* alpha,
                                  const void* beta,
                                  bool do_backward,
                                  bool with_workspace)
    {
        auto&& handle             = get_handle();
        miopenHandle_t handle_ptr = &handle;
        auto x_dev                = handle.Write(x.data);
        auto y_dev                = handle.Write(y.data);
        Workspace ws(with_workspace ? 4096 : 0);
        const auto result = hs::CaptureCall([&] {
            return miopenPoolingForward(handle_ptr,
                                        pool,
                                        alpha,
                                        &x.desc,
                                        x_dev.get(),
                                        beta,
                                        &y.desc,
                                        y_dev.get(),
                                        do_backward,
                                        ws.ptr(),
                                        ws.size());
        });
        handle.Finish();
        return result;
    }

    // Backward: x and y in type T, dy and dx in type D, as MIOpen reads them.
    template <class T, class D = T>
    static hs::CallResult Backward(miopenPoolingDescriptor_t pool,
                                   tensor<T>& x,
                                   tensor<T>& y,
                                   tensor<D>& dy,
                                   tensor<D>& dx,
                                   const void* alpha,
                                   const void* beta)
    {
        auto&& handle             = get_handle();
        miopenHandle_t handle_ptr = &handle;
        auto x_dev                = handle.Write(x.data);
        auto y_dev                = handle.Write(y.data);
        auto dy_dev               = handle.Write(dy.data);
        auto dx_dev               = handle.Write(dx.data);
        Workspace ws(4096);
        const auto result = hs::CaptureCall([&] {
            return miopenPoolingBackward(handle_ptr,
                                         pool,
                                         alpha,
                                         &y.desc,
                                         y_dev.get(),
                                         &dy.desc,
                                         dy_dev.get(),
                                         &x.desc,
                                         x_dev.get(),
                                         beta,
                                         &dx.desc,
                                         dx_dev.get(),
                                         ws.ptr());
        });
        handle.Finish();
        return result;
    }
};

constexpr float kTwo = 2.0f;

} // namespace

TEST(GPU_HipdnnShimPoolStatus_FP32, StatusMatchesMiopen)
{
    const auto expect_status =
        [](const char* name, const hs::CallResult& result, miopenStatus_t expected) {
            SCOPED_TRACE(name);
            hs::ExpectStatusParity(name, result, expected);
        };

    PoolData<float> avg;
    ASSERT_NO_FATAL_FAILURE(avg.Init(
        SmallCase(miopenPoolingAverage), miopenIndexUint8, miopenPoolingWorkspaceIndexImage));
    PoolData<double> avg_double;
    ASSERT_NO_FATAL_FAILURE(avg_double.Init(
        SmallCase(miopenPoolingAverage), miopenIndexUint8, miopenPoolingWorkspaceIndexImage));

    // alpha and beta are checked first of all.
    expect_status("alpha-not-one",
                  RawCall::Forward(avg.pool.handle, avg.x, avg.y, &kTwo, &hs::kZero, false, true),
                  miopenStatusUnknownError);
    expect_status(
        "beta-not-zero",
        RawCall::Forward(avg.pool.handle, avg.x, avg.y, &hs::kOne, &hs::kOne, false, true),
        miopenStatusUnknownError);
    // Order: alpha before the solver search, which would say NotImplemented for double.
    expect_status(
        "alpha-before-solver",
        RawCall::Forward(
            avg_double.pool.handle, avg_double.x, avg_double.y, &kTwo, &hs::kZero, false, true),
        miopenStatusUnknownError);

    // The rank is next. Order: rank before the solver search.
    {
        tensor<float> x3{std::vector<std::size_t>{2, 4, 8}};
        tensor<float> y3{std::vector<std::size_t>{2, 4, 4}};
        expect_status("rank-3",
                      RawCall::Forward(avg.pool.handle, x3, y3, &hs::kOne, &hs::kZero, false, true),
                      miopenStatusUnknownError);
        tensor<float> x6{std::vector<std::size_t>{1, 2, 2, 4, 4, 4}};
        tensor<float> y6{std::vector<std::size_t>{1, 2, 1, 2, 2, 2}};
        expect_status("rank-6",
                      RawCall::Forward(avg.pool.handle, x6, y6, &hs::kOne, &hs::kZero, false, true),
                      miopenStatusUnknownError);
        tensor<double> x3d{std::vector<std::size_t>{2, 4, 8}};
        tensor<double> y3d{std::vector<std::size_t>{2, 4, 4}};
        expect_status(
            "rank-before-solver",
            RawCall::Forward(avg_double.pool.handle, x3d, y3d, &hs::kOne, &hs::kZero, false, true),
            miopenStatusUnknownError);
    }

    // The same first checks on backward: alpha and beta, then the rank of dy, each before the
    // solver search, which would say NotImplemented for double.
    {
        expect_status(
            "backward-alpha-not-one",
            RawCall::Backward(avg.pool.handle, avg.x, avg.y, avg.dy, avg.dx, &kTwo, &hs::kZero),
            miopenStatusUnknownError);
        expect_status(
            "backward-beta-not-zero",
            RawCall::Backward(avg.pool.handle, avg.x, avg.y, avg.dy, avg.dx, &hs::kOne, &hs::kOne),
            miopenStatusUnknownError);
        expect_status("backward-alpha-before-solver",
                      RawCall::Backward(avg_double.pool.handle,
                                        avg_double.x,
                                        avg_double.y,
                                        avg_double.dy,
                                        avg_double.dx,
                                        &kTwo,
                                        &hs::kZero),
                      miopenStatusUnknownError);
        tensor<double> bx3{std::vector<std::size_t>{2, 4, 8}};
        tensor<double> by3{std::vector<std::size_t>{2, 4, 4}};
        tensor<double> bdy3{std::vector<std::size_t>{2, 4, 4}};
        tensor<double> bdx3{std::vector<std::size_t>{2, 4, 8}};
        expect_status(
            "backward-rank-before-solver",
            RawCall::Backward(avg_double.pool.handle, bx3, by3, bdy3, bdx3, &hs::kOne, &hs::kZero),
            miopenStatusUnknownError);
        expect_status("backward-double-has-no-solver",
                      RawCall::Backward(avg_double.pool.handle,
                                        avg_double.x,
                                        avg_double.y,
                                        avg_double.dy,
                                        avg_double.dx,
                                        &hs::kOne,
                                        &hs::kZero),
                      miopenStatusNotImplemented);
    }

#if POOL_USE_OUT_OF_RANGE_ENUM
    // An index type MIOpen does not define: its solvers name the type in their build parameters
    // for every mode, so backward fails with UnknownError, average pooling included.
    for(const auto mode : {miopenPoolingAverage, miopenPoolingMax})
    {
        PoolData<float> d;
        ASSERT_NO_FATAL_FAILURE(
            d.Init(SmallCase(mode), miopenIndexUint32, miopenPoolingWorkspaceIndexImage));
        ASSERT_EQ(miopenSetPoolingIndexType(d.pool.handle, static_cast<miopenIndexType_t>(7)),
                  miopenStatusSuccess);
        expect_status(mode == miopenPoolingMax ? "backward-undefined-index-max"
                                               : "backward-undefined-index-avg",
                      d.Backward(Route::Public),
                      miopenStatusUnknownError);
    }
#endif

    // Max pooling that keeps its index: the index must count the positions, and a workspace is
    // required. Both come before the solver search.
    {
        PoolCase wide = SmallCase();
        wide.dims     = {1, 2, 16, 16}; // 256 positions; a uint8 index counts at most 254
        PoolData<float> image;
        ASSERT_NO_FATAL_FAILURE(
            image.Init(wide, miopenIndexUint8, miopenPoolingWorkspaceIndexImage));
        expect_status("index-range-image",
                      RawCall::Forward(
                          image.pool.handle, image.x, image.y, &hs::kOne, &hs::kZero, true, true),
                      miopenStatusUnknownError);

        PoolCase big_window = SmallCase();
        big_window.dims     = {1, 2, 32, 32};
        big_window.window   = {16, 16};
        big_window.strides  = {16, 16};
        PoolData<float> mask;
        ASSERT_NO_FATAL_FAILURE(
            mask.Init(big_window, miopenIndexUint8, miopenPoolingWorkspaceIndexMask));
        expect_status(
            "index-range-mask",
            RawCall::Forward(mask.pool.handle, mask.x, mask.y, &hs::kOne, &hs::kZero, true, true),
            miopenStatusUnknownError);

        PoolData<float> plain;
        ASSERT_NO_FATAL_FAILURE(
            plain.Init(SmallCase(), miopenIndexUint32, miopenPoolingWorkspaceIndexImage));
        expect_status("null-workspace",
                      RawCall::Forward(
                          plain.pool.handle, plain.x, plain.y, &hs::kOne, &hs::kZero, true, false),
                      miopenStatusUnknownError);

        PoolData<double> double_max;
        ASSERT_NO_FATAL_FAILURE(
            double_max.Init(SmallCase(), miopenIndexUint32, miopenPoolingWorkspaceIndexImage));
        expect_status("null-workspace-before-solver",
                      RawCall::Forward(double_max.pool.handle,
                                       double_max.x,
                                       double_max.y,
                                       &hs::kOne,
                                       &hs::kZero,
                                       true,
                                       false),
                      miopenStatusUnknownError);
        PoolData<double> double_wide;
        ASSERT_NO_FATAL_FAILURE(
            double_wide.Init(wide, miopenIndexUint8, miopenPoolingWorkspaceIndexImage));
        expect_status("index-range-before-solver",
                      RawCall::Forward(double_wide.pool.handle,
                                       double_wide.x,
                                       double_wide.y,
                                       &hs::kOne,
                                       &hs::kZero,
                                       true,
                                       true),
                      miopenStatusUnknownError);

        // MIOpen does not check the descriptor's rank, so a call that also has an index fault
        // fails on the index first, with UnknownError. A 3-D descriptor over 4-D tensors.
        PoolData<float> rank_mismatch;
        ASSERT_NO_FATAL_FAILURE(
            rank_mismatch.Init(SmallCase3D(), miopenIndexUint8, miopenPoolingWorkspaceIndexImage));
        PoolData<float> flat_max;
        ASSERT_NO_FATAL_FAILURE(
            flat_max.Init(SmallCase(), miopenIndexUint8, miopenPoolingWorkspaceIndexImage));
        expect_status("descriptor-rank-null-workspace",
                      RawCall::Forward(rank_mismatch.pool.handle,
                                       flat_max.x,
                                       flat_max.y,
                                       &hs::kOne,
                                       &hs::kZero,
                                       true,
                                       false),
                      miopenStatusUnknownError);
        PoolData<float> flat_wide;
        ASSERT_NO_FATAL_FAILURE(
            flat_wide.Init(wide, miopenIndexUint8, miopenPoolingWorkspaceIndexImage));
        expect_status("descriptor-rank-index-range",
                      RawCall::Forward(rank_mismatch.pool.handle,
                                       flat_wide.x,
                                       flat_wide.y,
                                       &hs::kOne,
                                       &hs::kZero,
                                       true,
                                       true),
                      miopenStatusUnknownError);
    }

    // No solver: a data type MIOpen does not pool, and x and y in different types.
    expect_status(
        "double-has-no-solver",
        RawCall::Forward(
            avg_double.pool.handle, avg_double.x, avg_double.y, &hs::kOne, &hs::kZero, false, true),
        miopenStatusNotImplemented);
    {
        PoolData<half_float::half> half_y;
        ASSERT_NO_FATAL_FAILURE(half_y.Init(
            SmallCase(miopenPoolingAverage), miopenIndexUint8, miopenPoolingWorkspaceIndexImage));
        auto&& handle             = get_handle();
        miopenHandle_t handle_ptr = &handle;
        auto x_dev                = handle.Write(avg.x.data);
        auto y_dev                = handle.Write(half_y.y.data);
        const auto result         = hs::CaptureCall([&] {
            return miopenPoolingForward(handle_ptr,
                                        avg.pool.handle,
                                        &hs::kOne,
                                        &avg.x.desc,
                                        x_dev.get(),
                                        &hs::kZero,
                                        &half_y.y.desc,
                                        y_dev.get(),
                                        false,
                                        avg.ws.ptr(),
                                        avg.ws.size());
        });
        handle.Finish();
        expect_status("x-float-y-half", result, miopenStatusNotImplemented);
    }

    // Backward: no solver takes a mask index on 3-D max pooling.
    {
        PoolData<float> mask3d;
        ASSERT_NO_FATAL_FAILURE(
            mask3d.Init(SmallCase3D(), miopenIndexUint8, miopenPoolingWorkspaceIndexMask));
        expect_status(
            "backward-3d-mask", mask3d.Backward(Route::Public), miopenStatusNotImplemented);
    }

    // A null handle or descriptor is dereferenced before anything else.
    {
        auto&& handle             = get_handle();
        miopenHandle_t handle_ptr = &handle;
        auto x_dev                = handle.Write(avg.x.data);
        auto y_dev                = handle.Write(avg.y.data);
        const auto forward        = [&](miopenHandle_t h,
                                 miopenPoolingDescriptor_t pool,
                                 miopenTensorDescriptor_t xd,
                                 miopenTensorDescriptor_t yd) {
            return hs::CaptureCall([&] {
                return miopenPoolingForward(h,
                                            pool,
                                            &hs::kOne,
                                            xd,
                                            x_dev.get(),
                                            &hs::kZero,
                                            yd,
                                            y_dev.get(),
                                            false,
                                            avg.ws.ptr(),
                                            avg.ws.size());
            });
        };
        expect_status("null-handle",
                      forward(nullptr, avg.pool.handle, &avg.x.desc, &avg.y.desc),
                      miopenStatusBadParm);
        expect_status("null-pooling-descriptor",
                      forward(handle_ptr, nullptr, &avg.x.desc, &avg.y.desc),
                      miopenStatusBadParm);
        expect_status("null-x-descriptor",
                      forward(handle_ptr, avg.pool.handle, nullptr, &avg.y.desc),
                      miopenStatusBadParm);
        expect_status("null-y-descriptor",
                      forward(handle_ptr, avg.pool.handle, &avg.x.desc, nullptr),
                      miopenStatusBadParm);
    }
}

// ---------------------------------------------------------------------------
// Problems MIOpen serves and the forwarded path declines. Natively each is served, so each is a
// recorded divergence; with forwarding on each fails with UnsupportedOp and its own reason.

namespace {

void ExpectDeclined(const std::string& name, const hs::CallResult& result, const char* reason)
{
    SCOPED_TRACE(name);
    if(hs::ForwardingEnabled())
    {
        hs::ExpectDeclinedBecause(result, reason);
        hs::RecordServed(name, false);
        return;
    }
    EXPECT_EQ(result.status, miopenStatusSuccess) << result.message << '\n' << result.logged;
    hs::RecordServed(name, result.status == miopenStatusSuccess);
}

// For a problem that some engines serve and others do not, so whether it is served depends on
// which plugins are loaded. Natively it is served. Forwarded, it is either served, and the caller
// then compares the data with the CPU reference, or declined with its reason. It is not recorded
// as parity: the outcome belongs to the build, not to the wrapper.
bool ExpectServedOrDeclined(const std::string& name,
                            const hs::CallResult& result,
                            const char* reason)
{
    SCOPED_TRACE(name);
    const bool served = result.status == miopenStatusSuccess;
    if(!hs::ForwardingEnabled())
        EXPECT_TRUE(served) << result.message << '\n' << result.logged;
    else if(!served)
        hs::ExpectDeclinedBecause(result, reason);
    return served;
}

} // namespace

TEST(GPU_HipdnnShimPoolDeclined_FP32, UnsupportedProblemsAreDeclinedWithReason)
{
    {
        // The 2-D default.
        PoolData<float> d;
        ASSERT_NO_FATAL_FAILURE(
            d.Init(SmallCase(), miopenIndexUint8, miopenPoolingWorkspaceIndexMask));
        ExpectDeclined("forward-mask-index", d.Forward(Route::Public, true), "mask mode");
        ExpectDeclined("backward-mask-index", d.Backward(Route::Public), "mask mode");
    }
    {
        PoolData<float> d;
        ASSERT_NO_FATAL_FAILURE(d.Init(SmallCase(miopenPoolingMax, true),
                                       miopenIndexUint32,
                                       miopenPoolingWorkspaceIndexImage));
        ExpectDeclined("forward-nhwc-index",
                       d.Forward(Route::Public, true),
                       "forwarded only for NCHW and NCDHW");
        ExpectDeclined(
            "backward-nhwc-index", d.Backward(Route::Public), "forwarded only for NCHW and NCDHW");
    }
    for(const auto type : {miopenIndexUint16, miopenIndexUint64})
    {
        PoolData<float> d;
        ASSERT_NO_FATAL_FAILURE(d.Init(SmallCase(), type, miopenPoolingWorkspaceIndexImage));
        const std::string name = std::string("forward-index-") + IndexName(type);
        ExpectDeclined(name, d.Forward(Route::Public, true), "no integer type that its frontend");
        ExpectDeclined(std::string("backward-index-") + IndexName(type),
                       d.Backward(Route::Public),
                       "no integer type that its frontend");
    }
    {
        // The MIOpen default. hipDNN can describe a uint8 index (INT8), so the wrapper sends the
        // graph and the answer comes from hipDNN. Some engines take an INT8 index (miopen-provider
        // serves forward) and some do not (no backward engine takes it, and hip-kernel-provider
        // takes INT32 only), so each call is either served with the CPU reference's data or
        // declined because no engine matches.
        const PoolCase c = SmallCase();
        {
            PoolData<float> d;
            ASSERT_NO_FATAL_FAILURE(d.Init(c, miopenIndexUint8, miopenPoolingWorkspaceIndexImage));
            if(ExpectServedOrDeclined(
                   "forward-index-u8", d.Forward(Route::Public, true), "No engine configurations"))
            {
                tensor<float> reference_y{d.y.desc};
                std::vector<std::int64_t> reference_index;
                CpuPoolingForward(c, d.x, reference_y, &reference_index);
                ASSERT_NO_FATAL_FAILURE(ExpectSameValues(reference_y, d.y, "pooling result"));
                ASSERT_NO_FATAL_FAILURE(ExpectIndexMatches(
                    reference_index, d.Index(reference_index.size()), "max pooling index"));
            }
        }
        {
            // Native forward writes the indices, so a forwarded backward reads valid ones
            // whichever engines serve it: the mixed route.
            PoolData<float> d;
            ASSERT_NO_FATAL_FAILURE(d.Init(c, miopenIndexUint8, miopenPoolingWorkspaceIndexImage));
            const auto fwd = d.Forward(Route::Native, true);
            ASSERT_EQ(fwd.status, miopenStatusSuccess) << fwd.message << '\n' << fwd.logged;
            if(ExpectServedOrDeclined(
                   "backward-index-u8", d.Backward(Route::Public), "No engine configurations"))
            {
                tensor<float> reference_y{d.y.desc};
                std::vector<std::int64_t> reference_index;
                CpuPoolingForward(c, d.x, reference_y, &reference_index);
                tensor<float> reference_dx{d.dx.desc};
                CpuPoolingBackward(c, d.x, d.dy, reference_index, reference_dx);
                ASSERT_NO_FATAL_FAILURE(ExpectSameValues(reference_dx, d.dx, "pooling gradient"));
            }
        }
    }
    {
        // A uint8 index counts 254 positions. MIOpen refuses the forward call itself for a
        // larger image, but its backward checks nothing, so the forwarded path does. The wrapper
        // declines before any graph is built, so this holds whichever engines are installed.
        PoolCase wide = SmallCase();
        wide.dims     = {1, 2, 16, 16};
        PoolData<float> d;
        ASSERT_NO_FATAL_FAILURE(d.Init(wide, miopenIndexUint8, miopenPoolingWorkspaceIndexImage));
        ExpectDeclined(
            "backward-index-too-small", d.Backward(Route::Public), "cannot hold the positions");
    }
    {
        // x padded to 10 columns: NCHW strides that are not packed.
        PoolData<float> d;
        ASSERT_NO_FATAL_FAILURE(d.Init(SmallCase(miopenPoolingAverage),
                                       miopenIndexUint8,
                                       miopenPoolingWorkspaceIndexImage,
                                       {240, 80, 10, 1}));
        ExpectDeclined("non-packed-x", d.Forward(Route::Public, false), "packed NCHW, NHWC");
    }
    {
        // MIOpen does not check y, and computes the first 3 x 3 outputs.
        PoolData<float> d;
        ASSERT_NO_FATAL_FAILURE(d.Init(SmallCase(miopenPoolingAverage),
                                       miopenIndexUint8,
                                       miopenPoolingWorkspaceIndexImage,
                                       {},
                                       {2, 3, 3, 3}));
        ExpectDeclined("y-smaller-than-derived",
                       d.Forward(Route::Public, false),
                       "output shape MIOpen derives");
    }
    {
        PoolCase c = SmallCase(miopenPoolingAverage);
        c.dims     = {1, 2, 3, 3};
        c.window   = {5, 5};
        c.strides  = {1, 1};
        PoolData<float> d;
        ASSERT_NO_FATAL_FAILURE(d.Init(c, miopenIndexUint8, miopenPoolingWorkspaceIndexImage));
        ExpectDeclined("window-larger-than-input",
                       d.Forward(Route::Public, false),
                       "window larger than the padded input");
    }
    {
        // Pads of 2 around windows of 2: the outer windows lie wholly in the padding.
        PoolCase c = SmallCase();
        c.pads     = {2, 2};
        PoolData<float> d;
        ASSERT_NO_FATAL_FAILURE(d.Init(c, miopenIndexUint32, miopenPoolingWorkspaceIndexImage));
        ExpectDeclined(
            "max-pad-of-window", d.Forward(Route::Public, false), "padding of a window or more");
    }
    {
        // x is NCHW and y is NHWC.
        PoolData<float> d;
        ASSERT_NO_FATAL_FAILURE(d.Init(
            SmallCase(miopenPoolingAverage), miopenIndexUint8, miopenPoolingWorkspaceIndexImage));
        d.y = tensor<float>{miopenTensorNHWC, d.y.desc.GetLengths()};
        ASSERT_NO_FATAL_FAILURE(d.ResizeWorkspace());
        d.Reset();
        ExpectDeclined("layout-mismatch", d.Forward(Route::Public, false), "same layout");
    }
}

// ---------------------------------------------------------------------------
// What no MIOpen status covers: the forwarded path answers BadParm where MIOpen would dereference
// null, read out of bounds, or serve a descriptor of another rank as if it were the right one.
// With forwarding off those calls would crash MIOpen or run something else, so this asserts
// nothing then.

TEST(GPU_HipdnnShimPoolWrapperOnly_FP32, BadArgumentsAreRejectedWithBadParm)
{
    if(!hs::ForwardingEnabled())
        return;

    auto&& handle             = get_handle();
    miopenHandle_t handle_ptr = &handle;
    PoolData<float> d;
    ASSERT_NO_FATAL_FAILURE(
        d.Init(SmallCase(), miopenIndexUint32, miopenPoolingWorkspaceIndexImage));
    const auto forward = [&](const void* alpha,
                             const void* x,
                             const void* beta,
                             void* y,
                             void* workspace,
                             std::size_t workspace_size) {
        return hs::CaptureCall([&] {
            return miopenPoolingForward(handle_ptr,
                                        d.pool.handle,
                                        alpha,
                                        &d.x.desc,
                                        x,
                                        beta,
                                        &d.y.desc,
                                        y,
                                        true,
                                        workspace,
                                        workspace_size);
        });
    };
    const auto expect_bad = [](const char* name, const hs::CallResult& result, const char* reason) {
        SCOPED_TRACE(name);
        EXPECT_EQ(result.status, miopenStatusBadParm) << result.message;
        hs::ExpectForwardedDecline(result, reason);
    };

    expect_bad("null-alpha",
               forward(nullptr, d.x_dev.get(), &hs::kZero, d.y_dev.get(), d.ws.ptr(), d.ws.size()),
               "alpha and beta must not be null");
    expect_bad("null-beta",
               forward(&hs::kOne, d.x_dev.get(), nullptr, d.y_dev.get(), d.ws.ptr(), d.ws.size()),
               "alpha and beta must not be null");
    expect_bad("null-x",
               forward(&hs::kOne, nullptr, &hs::kZero, d.y_dev.get(), d.ws.ptr(), d.ws.size()),
               "x and y must not be null");
    expect_bad("null-y",
               forward(&hs::kOne, d.x_dev.get(), &hs::kZero, nullptr, d.ws.ptr(), d.ws.size()),
               "x and y must not be null");
    // MIOpen's overrun: a workspace smaller than the index.
    expect_bad(
        "short-workspace",
        forward(&hs::kOne, d.x_dev.get(), &hs::kZero, d.y_dev.get(), d.ws.ptr(), d.ws.size() - 1),
        "smaller than the index");

    // Backward: a null dy, dx or workspace.
    const auto backward = [&](const void* dy, void* dx, void* workspace) {
        return hs::CaptureCall([&] {
            return miopenPoolingBackward(handle_ptr,
                                         d.pool.handle,
                                         &hs::kOne,
                                         &d.y.desc,
                                         d.y_dev.get(),
                                         &d.dy.desc,
                                         dy,
                                         &d.x.desc,
                                         d.x_dev.get(),
                                         &hs::kZero,
                                         &d.dx.desc,
                                         dx,
                                         workspace);
        });
    };
    expect_bad(
        "null-dy", backward(nullptr, d.dx_dev.get(), d.ws.ptr()), "dy and dx must not be null");
    expect_bad(
        "null-dx", backward(d.dy_dev.get(), nullptr, d.ws.ptr()), "dy and dx must not be null");
    expect_bad("null-backward-workspace",
               backward(d.dy_dev.get(), d.dx_dev.get(), nullptr),
               "needs the workspace");

    // A descriptor of 3-D pooling over 4-D tensors.
    {
        PoolData<float> mismatched;
        ASSERT_NO_FATAL_FAILURE(mismatched.Init(
            SmallCase3D(miopenPoolingAverage), miopenIndexUint8, miopenPoolingWorkspaceIndexImage));
        PoolData<float> flat;
        ASSERT_NO_FATAL_FAILURE(flat.Init(
            SmallCase(miopenPoolingAverage), miopenIndexUint8, miopenPoolingWorkspaceIndexImage));
        const auto result = hs::CaptureCall([&] {
            return miopenPoolingForward(handle_ptr,
                                        mismatched.pool.handle,
                                        &hs::kOne,
                                        &flat.x.desc,
                                        flat.x_dev.get(),
                                        &hs::kZero,
                                        &flat.y.desc,
                                        flat.y_dev.get(),
                                        false,
                                        flat.ws.ptr(),
                                        flat.ws.size());
        });
        expect_bad("descriptor-rank", result, "two dimensions fewer");
    }

    // A window or stride below 1, or a pad below 0, would divide by zero or index out of bounds
    // in MIOpen. The y is the one the valid problem derives, so only the descriptor differs.
    {
        PoolData<float> valid;
        ASSERT_NO_FATAL_FAILURE(valid.Init(
            SmallCase(miopenPoolingAverage), miopenIndexUint8, miopenPoolingWorkspaceIndexImage));
        const auto run = [&](const char* name,
                             std::vector<int> window,
                             std::vector<int> pads,
                             std::vector<int> strides) {
            OwnedPooling bad;
            ASSERT_EQ(miopenCreatePoolingDescriptor(&bad.handle), miopenStatusSuccess);
            ASSERT_EQ(miopenSetNdPoolingDescriptor(bad.handle,
                                                   miopenPoolingAverage,
                                                   static_cast<int>(window.size()),
                                                   window.data(),
                                                   pads.data(),
                                                   strides.data()),
                      miopenStatusSuccess);
            const auto result = hs::CaptureCall([&] {
                return miopenPoolingForward(handle_ptr,
                                            bad.handle,
                                            &hs::kOne,
                                            &valid.x.desc,
                                            valid.x_dev.get(),
                                            &hs::kZero,
                                            &valid.y.desc,
                                            valid.y_dev.get(),
                                            false,
                                            valid.ws.ptr(),
                                            valid.ws.size());
            });
            expect_bad(name, result, "must be positive");
        };
        run("window-zero", {0, 2}, {0, 0}, {2, 2});
        run("window-negative", {2, -1}, {0, 0}, {2, 2});
        run("stride-zero", {2, 2}, {0, 0}, {0, 2});
        run("stride-negative", {2, 2}, {0, 0}, {2, -1});
        run("pad-negative", {2, 2}, {-1, 0}, {2, 2});
    }

    // The provider needs 16-byte aligned pointers for every tensor, not only the workspace. The
    // call is declined before it reads anything, so an offset into a buffer is safe.
    {
        const auto at = [](const void* base, std::size_t offset) {
            return static_cast<const char*>(base) + offset;
        };
        const auto expect_declined =
            [](const char* name, const hs::CallResult& result, const char* reason) {
                SCOPED_TRACE(name);
                hs::ExpectDeclinedBecause(result, reason);
            };
        expect_declined("unaligned-x",
                        forward(&hs::kOne,
                                at(d.x_dev.get(), 4),
                                &hs::kZero,
                                d.y_dev.get(),
                                d.ws.ptr(),
                                d.ws.size()),
                        "aligned x pointer");
        expect_declined("unaligned-y",
                        forward(&hs::kOne,
                                d.x_dev.get(),
                                &hs::kZero,
                                const_cast<char*>(at(d.y_dev.get(), 4)),
                                d.ws.ptr(),
                                d.ws.size()),
                        "aligned y pointer");
        expect_declined("unaligned-dy",
                        backward(at(d.dy_dev.get(), 4), d.dx_dev.get(), d.ws.ptr()),
                        "aligned dy pointer");
        expect_declined(
            "unaligned-dx",
            backward(d.dy_dev.get(), const_cast<char*>(at(d.dx_dev.get(), 4)), d.ws.ptr()),
            "aligned dx pointer");
    }

    // Backward only: x, dy and dx in one data type, and dx shaped like x, dy like y. MIOpen does
    // not check either, so a mismatched call would read a buffer of the wrong size.
    {
        PoolData<float> avg;
        ASSERT_NO_FATAL_FAILURE(avg.Init(
            SmallCase(miopenPoolingAverage), miopenIndexUint8, miopenPoolingWorkspaceIndexImage));
        const std::vector<std::size_t> y_dims = avg.y.desc.GetLengths();
        const std::vector<std::size_t> x_dims = avg.x.desc.GetLengths();
        const PoolCase c                      = SmallCase(miopenPoolingAverage);

        tensor<half_float::half> dy_half{LayoutOf(c), y_dims};
        tensor<half_float::half> dx_half{LayoutOf(c), x_dims};
        hs::ExpectDeclinedBecause(
            RawCall::Backward<float, half_float::half>(
                avg.pool.handle, avg.x, avg.y, dy_half, dx_half, &hs::kOne, &hs::kZero),
            "one data type");

        std::vector<std::size_t> bigger_x = x_dims;
        bigger_x[0] += 1;
        tensor<float> dx_bigger{LayoutOf(c), bigger_x};
        hs::ExpectDeclinedBecause(
            RawCall::Backward(
                avg.pool.handle, avg.x, avg.y, avg.dy, dx_bigger, &hs::kOne, &hs::kZero),
            "dx shaped like x");

        std::vector<std::size_t> bigger_y = y_dims;
        bigger_y[0] += 1;
        tensor<float> dy_bigger{LayoutOf(c), bigger_y};
        hs::ExpectDeclinedBecause(
            RawCall::Backward(
                avg.pool.handle, avg.x, avg.y, dy_bigger, avg.dx, &hs::kOne, &hs::kZero),
            "dy shaped like y");
    }
}

// ---------------------------------------------------------------------------
// One case per field of the plan key, run in this order in one process on one handle: the second
// problem differs from the first in that field alone, so a plan shared between them would run
// the first problem's graph on the second's buffers and fail the check. Not covered: the handle,
// because a plan that two handles shared would give the same results.

TEST(GPU_HipdnnShimPoolPlanKey_FP32, EachKeyFieldSeparatesPlans)
{
    const PoolCase base = SmallCase(miopenPoolingAverage);
    const auto check    = [&](const char* name, const PoolCase& first, const PoolCase& second) {
        SCOPED_TRACE(name);
        ASSERT_NO_FATAL_FAILURE(CheckRoundTrip<float>(first));
        ASSERT_NO_FATAL_FAILURE(CheckRoundTrip<float>(second));
    };
    const auto vary = [&](const std::function<void(PoolCase&)>& edit) {
        PoolCase changed = base;
        edit(changed);
        return changed;
    };

    check("mode", base, vary([](PoolCase& c) { c.mode = miopenPoolingAverageInclusive; }));
    check("mode-max", base, vary([](PoolCase& c) { c.mode = miopenPoolingMax; }));
    // Each pair below differs in one field and has the same x and y, so a key that dropped the
    // field would share one plan between the two problems.
    const auto shaped = [&](std::vector<std::size_t> dims,
                            std::vector<int> window,
                            std::vector<int> strides,
                            std::vector<int> pads) {
        PoolCase c = base;
        c.dims     = dims;
        c.window   = window;
        c.strides  = strides;
        c.pads     = pads;
        return c;
    };
    check("window",
          shaped({1, 2, 9, 9}, {2, 2}, {2, 2}, {0, 0}),
          shaped({1, 2, 9, 9}, {3, 3}, {2, 2}, {0, 0}));
    check("pad",
          shaped({1, 2, 8, 8}, {3, 3}, {4, 4}, {0, 0}),
          shaped({1, 2, 8, 8}, {3, 3}, {4, 4}, {1, 1}));
    // Strides 4 and 5 both give two windows over 9 inputs, but at positions {0, 4} and {0, 5}.
    check("stride",
          shaped({1, 2, 9, 9}, {3, 3}, {4, 4}, {0, 0}),
          shaped({1, 2, 9, 9}, {3, 3}, {5, 5}, {0, 0}));
    check("input-dims", base, vary([](PoolCase& c) { c.dims = {2, 3, 10, 10}; }));
    check("layout", base, vary([](PoolCase& c) { c.channelsLast = true; }));
    check("rank", base, SmallCase3D(miopenPoolingAverage));

    // With and without an index: the graph differs in its index tensor. The index type and the
    // index mode are part of the key too, but only Uint32 and image mode are forwarded, so no two
    // served problems differ in either and their separation cannot be observed.
    const PoolCase max_case = SmallCase();
    ASSERT_NO_FATAL_FAILURE(CheckForward<float>(max_case, false));
    ASSERT_NO_FATAL_FAILURE(CheckForward<float>(max_case, true, miopenIndexUint32));

    // The data type, and the direction: forward, then backward of the same problem.
    ASSERT_NO_FATAL_FAILURE(CheckForward<float>(base));
    ASSERT_NO_FATAL_FAILURE(CheckForward<half_float::half>(base));
    ASSERT_NO_FATAL_FAILURE(CheckForward<bfloat16>(base));
    ASSERT_NO_FATAL_FAILURE(CheckRoundTrip<float>(base));
}

// ---------------------------------------------------------------------------
// Corners of the call itself: what the caller may leave out, and where the workspace sits.

namespace {

// The CPU gradient of `d`'s problem, from the forward the CPU reference ran.
template <class T>
void ExpectGradientMatches(const PoolCase& c, const PoolData<T>& d, const char* what)
{
    tensor<T> reference_y{d.y.desc};
    std::vector<std::int64_t> reference_index;
    CpuPoolingForward(c, d.x, reference_y, &reference_index);
    tensor<T> reference_dx{d.dx.desc};
    CpuPoolingBackward(c, d.x, d.dy, reference_index, reference_dx);
    ASSERT_NO_FATAL_FAILURE(CheckResult(c, reference_dx, d.dx, what));
}

template <class T>
void ExpectResultMatches(const PoolCase& c, const PoolData<T>& d, const char* what)
{
    tensor<T> reference_y{d.y.desc};
    CpuPoolingForward(c, d.x, reference_y, nullptr);
    ASSERT_NO_FATAL_FAILURE(CheckResult(c, reference_y, d.y, what));
}

} // namespace

// The header tells a caller that does not want the backward pass to pass no workspace, so this
// is the most common call there is. Average pooling never uses the workspace, so it may be null
// even when do_backward is set.
TEST(GPU_HipdnnShimPoolCorners_FP32, ForwardWithoutBackwardNeedsNoWorkspace)
{
    for(const auto& base : {SmallCase(), SmallCase3D()})
    {
        for(const auto mode :
            {miopenPoolingMax, miopenPoolingAverage, miopenPoolingAverageInclusive})
        {
            PoolCase c = base;
            c.mode     = mode;
            SCOPED_TRACE(std::string(ModeName(mode)) + (c.dims.size() == 4 ? "-2d" : "-3d"));
            for(const bool do_backward : {false, true})
            {
                if(do_backward && mode == miopenPoolingMax)
                    continue; // max pooling that keeps its index needs the workspace
                SCOPED_TRACE(do_backward ? "do_backward" : "inference");
                PoolData<float> d;
                ASSERT_NO_FATAL_FAILURE(
                    d.Init(c, miopenIndexUint8, miopenPoolingWorkspaceIndexImage));
                const auto call = d.Forward(Route::Public, do_backward, nullptr, 0);
                ASSERT_EQ(call.status, miopenStatusSuccess) << call.message << '\n' << call.logged;
                ASSERT_NO_FATAL_FAILURE(ExpectResultMatches(c, d, "pooling result"));
            }
        }
    }
}

// MIOpen's backward never reads y or x, so a caller may pass null for both. The wrapper must not
// start requiring them.
TEST(GPU_HipdnnShimPoolCorners_FP32, BackwardNeverReadsYAndX)
{
    for(const auto& base : {SmallCase(), SmallCase3D()})
    {
        for(const auto mode : {miopenPoolingMax, miopenPoolingAverage})
        {
            for(const auto backward : {Route::Public, Route::Native})
            {
                PoolCase c = base;
                c.mode     = mode;
                SCOPED_TRACE(std::string(ModeName(mode)) + (c.dims.size() == 4 ? "-2d" : "-3d") +
                             (backward == Route::Public ? "-public" : "-native"));
                PoolData<float> d;
                ASSERT_NO_FATAL_FAILURE(
                    d.Init(c, miopenIndexUint32, miopenPoolingWorkspaceIndexImage));
                const auto fwd = d.Forward(Route::Public, mode == miopenPoolingMax);
                ASSERT_EQ(fwd.status, miopenStatusSuccess) << fwd.message << '\n' << fwd.logged;
                const auto bwd = d.Backward(backward, d.ws.ptr(), true);
                ASSERT_EQ(bwd.status, miopenStatusSuccess) << bwd.message << '\n' << bwd.logged;
                ASSERT_NO_FATAL_FAILURE(ExpectGradientMatches(c, d, "pooling gradient"));
            }
        }
    }
}

// Only max pooling declines a pad of the window or more. Average pooling is served, and a window
// wholly in the padding averages nothing: the exclusive divisor falls back to 1, the inclusive
// one is the whole window, and either way the result is 0. The catalog keeps every pad below its
// window, so none of its cases has such a window.
TEST(GPU_HipdnnShimPoolCorners_FP32, AverageWindowWhollyInThePadding)
{
    PoolCase flat = SmallCase(miopenPoolingAverage);
    flat.dims     = {2, 3, 6, 6};
    flat.pads     = {2, 2};
    PoolCase deep = SmallCase3D(miopenPoolingAverage);
    deep.dims     = {1, 2, 4, 4, 4};
    deep.pads     = {2, 2, 2};
    for(const auto& base : {flat, deep})
    {
        for(const auto mode : {miopenPoolingAverage, miopenPoolingAverageInclusive})
        {
            PoolCase c = base;
            c.mode     = mode;
            SCOPED_TRACE(std::string(ModeName(mode)) + (c.dims.size() == 4 ? "-2d" : "-3d"));
            ASSERT_NO_FATAL_FAILURE(CheckRoundTrip<float>(c));
        }
    }
}

// A window as large as the input leaves one output element per plane.
TEST(GPU_HipdnnShimPoolCorners_FP32, GlobalPooling)
{
    PoolCase flat = SmallCase();
    flat.dims     = {2, 3, 7, 7};
    flat.window   = {7, 7};
    flat.strides  = {1, 1};
    PoolCase deep = SmallCase3D();
    deep.dims     = {1, 2, 4, 5, 5};
    deep.window   = {4, 5, 5};
    deep.strides  = {1, 1, 1};
    for(const auto& base : {flat, deep})
    {
        for(const auto mode :
            {miopenPoolingMax, miopenPoolingAverage, miopenPoolingAverageInclusive})
        {
            PoolCase c = base;
            c.mode     = mode;
            for(const auto type : {miopenIndexUint32})
            {
                SCOPED_TRACE(std::string(ModeName(mode)) + (c.dims.size() == 4 ? "-2d-" : "-3d-") +
                             IndexName(type));
                ASSERT_NO_FATAL_FAILURE(CheckRoundTrip<float>(c, type));
            }
        }
    }
}

// A dimension of 1 makes some strides arbitrary, so the layout checks of the wrapper and of the
// engine could read it differently.
TEST(GPU_HipdnnShimPoolCorners_FP32, DimensionsOfOne)
{
    // clang-format off
    const std::vector<Geometry> shapes = {
        {"n1c1",   {1, 1, 8, 8},    {2, 2},    {0, 0},    {2, 2}},
        {"n1",     {1, 3, 8, 8},    {2, 2},    {0, 0},    {2, 2}},
        {"c1",     {2, 1, 8, 8},    {2, 2},    {0, 0},    {2, 2}},
        {"h1",     {2, 3, 1, 8},    {1, 2},    {0, 0},    {1, 2}},
        {"d_n1c1", {1, 1, 4, 6, 6}, {2, 2, 2}, {0, 0, 0}, {2, 2, 2}},
        {"d_h1",   {2, 3, 4, 1, 6}, {2, 1, 2}, {0, 0, 0}, {2, 1, 2}},
    };
    // clang-format on
    for(const auto& shape : shapes)
    {
        for(const auto mode :
            {miopenPoolingMax, miopenPoolingAverage, miopenPoolingAverageInclusive})
        {
            for(const bool channels_last : {false, true})
            {
                // Max pooling's index is forwarded for NCHW and NCDHW only.
                if(mode == miopenPoolingMax && channels_last)
                    continue;
                const PoolCase c = MakeCase(shape, mode, channels_last);
                SCOPED_TRACE(c.name);
                ASSERT_NO_FATAL_FAILURE(CheckRoundTrip<float>(c));
            }
        }
    }
}

// miopenPoolingGetWorkSpaceSize, the first query, assumes a 1-byte index whatever the descriptor
// says. With a Uint32 index its answer is a quarter of what forward writes. MIOpen overruns the
// buffer without a word, so only the forwarded path is run: it refuses, and writes nothing. The
// buffer is the size the second query gives, so a call that did write would stay in bounds.
TEST(GPU_HipdnnShimPoolWrapperOnly_FP32, WorkspaceFromTheFirstQueryIsRejectedForAWideIndex)
{
    if(!hs::ForwardingEnabled())
        return;

    PoolData<float> d;
    ASSERT_NO_FATAL_FAILURE(
        d.Init(SmallCase(), miopenIndexUint32, miopenPoolingWorkspaceIndexImage));
    std::size_t first_query = 0;
    ASSERT_EQ(miopenPoolingGetWorkSpaceSize(&d.y.desc, &first_query), miopenStatusSuccess);
    ASSERT_LT(first_query, d.ws.size());

    const auto call = d.Forward(Route::Public, true, d.ws.ptr(), first_query);
    EXPECT_EQ(call.status, miopenStatusBadParm) << call.message;
    hs::ExpectForwardedDecline(call, "smaller than the index");
    for(const float value : d.y.data)
        ASSERT_EQ(value, 777.0f) << "a refused forward wrote y";
    for(const auto byte : d.ws.template Read<std::vector<std::uint8_t>>())
        ASSERT_EQ(byte, 0x5a) << "a refused forward wrote the workspace";
}

// A framework hands out workspaces from one large buffer, so the pointer is not the start of an
// allocation. hipDNN's backend refuses a pointer that is not 16-byte aligned, and MIOpen takes
// any, so an offset that is not a multiple of 16 is declined (K12) and one that is must be served
// and leave the bytes on either side as they were. Natively every offset is served.
TEST(GPU_HipdnnShimPoolCorners_FP32, WorkspaceAtAnOffsetInALargerBuffer)
{
    // Only Uint32 is forwarded, and its alignment is the pointer's, so the offsets that are and
    // are not a multiple of 16 cover what the check does. An offset of 2 is not even aligned
    // for the index type, which MIOpen takes anyway.
    const std::array<std::pair<miopenIndexType_t, std::size_t>, 5> cases = {{
        {miopenIndexUint32, 2},
        {miopenIndexUint32, 4},
        {miopenIndexUint32, 16},
        {miopenIndexUint32, 32},
        {miopenIndexUint32, 256},
    }};
    for(const auto& [type, offset] : cases)
    {
        const std::string name = std::string(IndexName(type)) + "-at-" + std::to_string(offset);
        SCOPED_TRACE(name);
        const PoolCase c = SmallCase();
        PoolData<float> d;
        ASSERT_NO_FATAL_FAILURE(d.Init(c, type, miopenPoolingWorkspaceIndexImage));
        const std::size_t needed = d.ws.size();
        Workspace arena(needed + 512);
        ASSERT_EQ(hipMemset(arena.ptr(), 0x5a, arena.size()), hipSuccess);
        void* at           = static_cast<char*>(arena.ptr()) + offset;
        const bool aligned = offset % 16 == 0;

        const auto fwd = d.Forward(Route::Public, true, at, needed);
        if(hs::ForwardingEnabled() && !aligned)
        {
            hs::ExpectDeclinedBecause(fwd, "16-byte aligned");
            hs::RecordServed("workspace-" + name, false);
            for(const auto byte : arena.template Read<std::vector<std::uint8_t>>())
                ASSERT_EQ(byte, 0x5a) << "a declined forward wrote the workspace";
            continue;
        }
        ASSERT_EQ(fwd.status, miopenStatusSuccess) << fwd.message << '\n' << fwd.logged;
        hs::RecordServed("workspace-" + name, true);

        tensor<float> reference_y{d.y.desc};
        std::vector<std::int64_t> reference_index;
        CpuPoolingForward(c, d.x, reference_y, &reference_index);
        const std::size_t width = IndexWidth(type);
        const auto bytes        = arena.template Read<std::vector<std::uint8_t>>();
        for(std::size_t i = 0; i < bytes.size(); ++i)
        {
            const bool in_index = i >= offset && i < offset + reference_index.size() * width;
            if(in_index)
                continue;
            ASSERT_EQ(bytes[i], 0x5a) << "byte " << i << " outside the index was written";
        }
        for(std::size_t i = 0; i < reference_index.size(); ++i)
        {
            std::uint64_t value = 0;
            std::memcpy(&value, bytes.data() + offset + i * width, width);
            ASSERT_EQ(value, static_cast<std::uint64_t>(reference_index[i])) << "index entry " << i;
        }

        const auto bwd = d.Backward(Route::Public, at, false);
        ASSERT_EQ(bwd.status, miopenStatusSuccess) << bwd.message << '\n' << bwd.logged;
        ASSERT_NO_FATAL_FAILURE(ExpectGradientMatches(c, d, "pooling gradient"));
    }
}

// A window with no element above -FLT_MAX has no maximum: all NaN, all -inf, or all -FLT_MAX.
// The kernels start from different values, so they disagree on what they write (K8): MIOpen
// writes index 0, hipDNN an index of all ones that no position equals, and in half precision
// MIOpen writes the lowest half (-65504) where hipDNN writes -inf. Recorded, not asserted
// equal: both modes must keep writing exactly these, so a change in either shows up.
template <class T>
void RecordNoMaximum(const std::string& name, float value)
{
    PoolData<T> d;
    ASSERT_NO_FATAL_FAILURE(
        d.Init(SmallCase(), miopenIndexUint32, miopenPoolingWorkspaceIndexImage));
    std::fill(d.x.data.begin(), d.x.data.end(), static_cast<T>(value));
    d.x_dev         = get_handle().Write(d.x.data);
    const auto call = d.Forward(Route::Public, true);
    ASSERT_EQ(call.status, miopenStatusSuccess) << call.message << '\n' << call.logged;
    const float y = static_cast<float>(d.y.data[0]);
    hs::RecordParity("no_maximum_y_" + name, std::isinf(y) ? "-inf" : std::to_string(y));
    hs::RecordParity("no_maximum_index_" + name, std::to_string(d.Index(1)[0]));
}

TEST(GPU_HipdnnShimPoolCorners_FP32, WindowWithNoMaximumIsRecorded)
{
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    ASSERT_NO_FATAL_FAILURE(RecordNoMaximum<float>("f32-neg-inf", -inf));
    ASSERT_NO_FATAL_FAILURE(RecordNoMaximum<float>("f32-nan", nan));
    ASSERT_NO_FATAL_FAILURE(RecordNoMaximum<float>("f32-lowest", -FLT_MAX));
    ASSERT_NO_FATAL_FAILURE(RecordNoMaximum<half_float::half>("f16-neg-inf", -inf));
    ASSERT_NO_FATAL_FAILURE(RecordNoMaximum<half_float::half>("f16-nan", nan));
    ASSERT_NO_FATAL_FAILURE(RecordNoMaximum<bfloat16>("bf16-neg-inf", -inf));
}
