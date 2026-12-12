/*
MIT License

Copyright (c) 2026 Advanced Micro Devices, Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

#include <gtest/gtest.h>
#include <rpp/rpp.h>

#include <cstring>
#include <string>
#include <vector>

#include "framework/backend_memory.hpp"
#include "framework/compare.hpp"
#include "framework/config_param.hpp"
#include "framework/dtype.hpp"
#include "framework/intensity.hpp"
#include "framework/nd_config_param.hpp"
#include "framework/skip_list.hpp"
#include "framework/tensor_setup.hpp"
#include "reference/slice_ref.hpp"

using namespace rpptest;

namespace {

// slice is not rank-agnostic: it dispatches on numDims and on the descriptor's layout, which must
// agree with the rank:
//
//   numDims 3 -> (N,H,W)         layout NCHW   -- no channel axis
//   numDims 4 -> (N,C,H,W)       layout NCHW   -- planar
//              (N,H,W,C)       layout NHWC   -- packed
//   numDims 5 -> (N,C,D,H,W)     layout NCDHW  -- planar
//              (N,D,H,W,C)     layout NDHWC  -- packed
//
// HOST planar takes C = 1 or 3 (get_layout_params only handles those) and HIP packed C = 3. The
// kernels apply the anchor to the spatial axes only, so the channel axis is passed through whole.
enum class SliceLayout { Planar, Packed };

// Inside: the slice lies within the ROI (no padding). Padded: the slice runs off the trailing end
// of every spatial axis, so the border must be fillValue. PaddedTail: Padded with a 0 width anchor,
// so the width tail is tested independently of the width-anchor offset. DensePadded: Padded with a
// dense destination stride, so the fill must cover the sample exactly with no row slack to absorb
// an off-by-one.
enum class SliceKind { Inside, Padded, PaddedTail, DensePadded };

struct SliceParams {
    SliceLayout layout;
    SliceKind kind;
    std::string name() const {
        static const char* const kKindNames[] = {"_Inside", "_Padded", "_PaddedTail",
                                                 "_DensePadded"};
        return std::string(layout == SliceLayout::Planar ? "Planar" : "Packed") +
               kKindNames[static_cast<int>(kind)];
    }
};

constexpr Rpp32u kChannels = 3;

// Per-sample extents for a rank, in the op's own layout order. Spatial extents are deliberately
// distinct and not all multiples of 8, so a vectorized copy that skips its remainder shows up.
NdDims slice_extents(Rpp32u nDim, SliceLayout layout) {
    const bool planar = layout == SliceLayout::Planar;
    switch (nDim) {
        case 2:
            return {2, 24, 32};  // N,H,W
        case 3:
            return planar ? NdDims{2, kChannels, 12, 20}   // N,C,H,W
                          : NdDims{2, 12, 20, kChannels};  // N,H,W,C
        default:
            return planar ? NdDims{2, kChannels, 4, 10, 20}   // N,C,D,H,W
                          : NdDims{2, 4, 10, 20, kChannels};  // N,D,H,W,C
    }
}

RpptLayout rpp_layout(Rpp32u nDim, SliceLayout layout) {
    if (nDim == 2) return RpptLayout::NCHW;  // (N,H,W): the numDims==2 path takes no channel axis
    if (nDim == 3) return layout == SliceLayout::Planar ? RpptLayout::NCHW : RpptLayout::NHWC;
    return layout == SliceLayout::Planar ? RpptLayout::NCDHW : RpptLayout::NDHWC;
}

// Which per-sample axis holds the channels, or -1 when there is none (rank 2). Planar layouts put
// it first, packed layouts last.
int channel_axis(Rpp32u nDim, SliceLayout layout) {
    if (nDim == 2) return -1;
    return layout == SliceLayout::Planar ? 0 : static_cast<int>(nDim) - 1;
}

// The per-sample width axis: innermost for planar, one in from the end for packed (whose innermost
// axis is the channel axis).
int width_axis(Rpp32u nDim, SliceLayout layout) {
    return static_cast<int>(nDim) - (layout == SliceLayout::Packed && nDim > 2 ? 2 : 1);
}

// Spatial axes (except the PaddedTail width axis) use a non-zero, axis-dependent anchor so a
// dropped or transposed anchor term cannot pass.
Rpp32s anchor_for(Rpp32u axis, int channelAxis, int widthAxis, SliceKind kind) {
    if (static_cast<int>(axis) == channelAxis) return 0;
    if (kind == SliceKind::PaddedTail && static_cast<int>(axis) == widthAxis) return 0;
    return 1 + static_cast<Rpp32s>(axis % 2);
}

Rpp32s shape_for(Rpp32u axis, Rpp32u extent, int channelAxis, int widthAxis, SliceKind kind) {
    if (static_cast<int>(axis) == channelAxis) return static_cast<Rpp32s>(extent);
    const Rpp32s anchor = anchor_for(axis, channelAxis, widthAxis, kind);
    if (kind != SliceKind::Inside) return static_cast<Rpp32s>(extent) - anchor + 2;
    const Rpp32s length = static_cast<Rpp32s>(extent) - anchor - 1;
    return length < 1 ? 1 : length;
}

// The header does not say whether fillValue points to the tensor dtype or to Rpp32f; zero reads the
// same either way.
constexpr double kFillValue = 0.0;

template <typename T>
void run_slice(const NdConfig& cfg, const SliceParams& p) {
    const Rpp32u nDim = cfg.nDim;
    const NdDims srcDims = slice_extents(nDim, p.layout);
    const Rpp32u batch = srcDims[0];
    const RpptLayout layout = rpp_layout(nDim, p.layout);
    const int channelAxis = channel_axis(nDim, p.layout);
    const int widthAxis = width_axis(nDim, p.layout);

    // One destination descriptor for the batch, so every sample gets the same anchor and shape.
    NdDims dstDims(nDim + 1);
    dstDims[0] = batch;
    for (Rpp32u a = 0; a < nDim; ++a)
        dstDims[a + 1] =
            static_cast<Rpp32u>(shape_for(a, srcDims[a + 1], channelAxis, widthAxis, p.kind));

    // Descriptors are device-addressable for HIP: the ND kernels read dims/strides on device.
    // Width is row-padded: slice stores a full 8-element vector for each row tail, so with dense
    // strides the tail store would land in the next row. DensePadded leaves the destination dense.
    const int padAxis = widthAxis + 1;
    GenericDescriptor srcDesc(cfg.backend, srcDims, cfg.dtypeIn, layout, padAxis);
    GenericDescriptor dstDesc(cfg.backend, dstDims, cfg.dtypeIn, layout,
                              p.kind == SliceKind::DensePadded ? -1 : padAxis);

    const std::size_t srcCount = generic_element_count(*srcDesc);
    const std::size_t dstCount = generic_element_count(*dstDesc);
    const std::size_t srcBytes = generic_byte_size(*srcDesc, cfg.dtypeIn);
    const std::size_t dstBytes = generic_byte_size(*dstDesc, cfg.dtypeIn);

    // anchor/shape/roi must be host-accessible: the op reads them on the host to size each launch.
    PinnedArray<Rpp32s> anchor(cfg.backend, static_cast<std::size_t>(batch) * nDim);
    PinnedArray<Rpp32s> shape(cfg.backend, static_cast<std::size_t>(batch) * nDim);
    for (Rpp32u n = 0; n < batch; ++n)
        for (Rpp32u a = 0; a < nDim; ++a) {
            const std::size_t i = static_cast<std::size_t>(n) * nDim + a;
            anchor[i] = anchor_for(a, channelAxis, widthAxis, p.kind);
            shape[i] = static_cast<Rpp32s>(dstDims[a + 1]);
        }
    const std::vector<Rpp32u> roiVec = make_nd_roi_tensor(srcDims);  // the whole source tensor
    PinnedArray<Rpp32u> roi(cfg.backend, roiVec.size());
    for (std::size_t i = 0; i < roiVec.size(); ++i) roi[i] = roiVec[i];

    // fillValue is dereferenced on the device by the HIP fill kernel, so it is pinned too.
    PinnedArray<T> fillValue(cfg.backend, 1);
    fillValue[0] = from_double<T>(kFillValue);

    // actual is seeded with a sentinel so an element the op leaves untouched is a mismatch.
    // fill_input_nd poisons the row slack, so a kernel that reads slack cannot pass.
    std::vector<T> input(srcCount), golden(dstCount), actual(dstCount);
    fill_input_nd<T>(input.data(), *srcDesc, cfg.dtypeIn);
    slice_reference<T>(input.data(), golden.data(), *srcDesc, *dstDesc, anchor.data(), shape.data(),
                       roi.data(), kFillValue);
    std::memset(actual.data(), 0xCD, dstBytes);

    DeviceTensor src(cfg.backend, srcBytes), dst(cfg.backend, dstBytes);
    src.write(input.data(), srcBytes);
    dst.write(actual.data(), dstBytes);  // seed the destination with the sentinel

    RppHandle handle(cfg.backend, batch);
    ASSERT_EQ(rppt_slice(src.ptr(), srcDesc.get(), dst.ptr(), dstDesc.get(), anchor.data(),
                         shape.data(), fillValue.data(), p.kind != SliceKind::Inside, roi.data(),
                         handle.get(), cfg.backend),
              RPP_SUCCESS);

    handle.sync();  // drain the op's stream before copying results back
    dst.read(actual.data(), dstBytes);

    EXPECT_TRUE(compare_nd<T>(actual.data(), golden.data(), *dstDesc, 0.0));
}

// One descriptor no slice kernel handles per negative case. The op must reject it rather than
// return RPP_SUCCESS with the destination untouched or wrong. The cases are numDims 4 and 5 (the 3D
// and 4D configs): numDims 2 and 3 take any layout and have no channel axis.
//   OtherRankLayout - the source tagged with the other rank's layout (numDims 4 tagged NCDHW or
//                     NDHWC, numDims 5 tagged NCHW or NHWC).
//   DstRankMismatch - a destination of the other rank, tagged with the source layout.
//   FiveChannels    - five channels where the kernels take a fixed count: HOST planar (1 or 3)
//                     and HIP packed (3).
enum class SliceFault { OtherRankLayout, DstRankMismatch, FiveChannels };

struct SliceNegativeParams {
    SliceLayout layout;
    SliceFault fault;
    std::string name() const {
        static const char* const kFaultNames[] = {"_OtherRankLayout", "_DstRankMismatch", "_C5"};
        return std::string(layout == SliceLayout::Planar ? "Planar" : "Packed") +
               kFaultNames[static_cast<int>(fault)];
    }
};

// The layout whose kernels take a fixed channel count on this backend. HIP planar and HOST packed
// slice any channel count, so five channels are out of contract only in this layout.
SliceLayout fixed_channel_layout(RppBackend backend) {
    return backend == RPP_HOST_BACKEND ? SliceLayout::Planar : SliceLayout::Packed;
}

// Runs slice on a descriptor pair (zero anchor, the whole source as the shape) and returns its
// status.
RppStatus slice_status(const NdConfig& cfg, const NdDims& dims, const NdDims& dstDims,
                       RpptLayout layout) {
    const Rpp32u nDim = nd_rank(dims);
    const Rpp32u batch = dims[0];
    GenericDescriptor srcDesc(cfg.backend, dims, cfg.dtypeIn, layout);
    GenericDescriptor dstDesc(cfg.backend, dstDims, cfg.dtypeIn, layout);
    // An op that accepts mismatched ranks copies the source extents through the destination
    // strides, which can run past either descriptor's size; the headroom keeps such a call inside
    // both buffers so only its status is checked.
    const std::size_t bytes =
        2 * (generic_byte_size(*srcDesc, cfg.dtypeIn) + generic_byte_size(*dstDesc, cfg.dtypeIn));

    PinnedArray<Rpp32s> anchor(cfg.backend, static_cast<std::size_t>(batch) * nDim);
    PinnedArray<Rpp32s> shape(cfg.backend, static_cast<std::size_t>(batch) * nDim);
    for (Rpp32u n = 0; n < batch; ++n)
        for (Rpp32u a = 0; a < nDim; ++a) {
            anchor[static_cast<std::size_t>(n) * nDim + a] = 0;
            shape[static_cast<std::size_t>(n) * nDim + a] = static_cast<Rpp32s>(dims[a + 1]);
        }
    const std::vector<Rpp32u> roiVec = make_nd_roi_tensor(dims);
    PinnedArray<Rpp32u> roi(cfg.backend, roiVec.size());
    for (std::size_t i = 0; i < roiVec.size(); ++i) roi[i] = roiVec[i];
    PinnedArray<Rpp32f> fillValue(cfg.backend, 1);
    fillValue[0] = 0.0f;

    DeviceTensor src(cfg.backend, bytes), dst(cfg.backend, bytes);
    RppHandle handle(cfg.backend, batch);
    const RppStatus status =
        rppt_slice(src.ptr(), srcDesc.get(), dst.ptr(), dstDesc.get(), anchor.data(), shape.data(),
                   fillValue.data(), false, roi.data(), handle.get(), cfg.backend);
    handle.sync();
    return status;
}

// Only the status is asserted: the header lists these restrictions but not which RPP_ERROR* each
// one returns.
void run_slice_negative(const NdConfig& cfg, const SliceNegativeParams& op) {
    NdDims dims = slice_extents(cfg.nDim, op.layout);
    NdDims dstDims = dims;
    RpptLayout layout = rpp_layout(cfg.nDim, op.layout);
    const Rpp32u otherRank = cfg.nDim == 3 ? 4 : 3;
    switch (op.fault) {
        case SliceFault::OtherRankLayout:
            layout = rpp_layout(otherRank, op.layout);
            break;
        case SliceFault::DstRankMismatch:
            dstDims = slice_extents(otherRank, op.layout);
            break;
        case SliceFault::FiveChannels:
            dims[channel_axis(cfg.nDim, op.layout) + 1] = 5;
            dstDims = dims;
            break;
    }
    EXPECT_NE(slice_status(cfg, dims, dstDims, layout), RPP_SUCCESS)
        << "slice accepted a descriptor no slice kernel handles (" << op.name() << ")";
}

}  // namespace

// Full name:
// Misc_Geometric/SliceTest.Correctness/<Backend>_<DTypeConv>_<Rank>_<Layout>_<Kind>_<Shape> (the
// shape token is the nominal rank shape, not the extents from slice_extents).
class SliceTest : public SkipListTest<NdWithParams<SliceParams>> {};

// Planar cases are skipped rather than run: the HOST planar paths write past the destination buffer
// and abort the whole test binary. Skipping keeps the cases visible in the listing.
constexpr char kPlanarSkip[] =
    "slice HOST planar writes past the destination buffer (destination channel pointer advanced by "
    "the source channel stride) and aborts the test binary";
constexpr char kHipDenseSkip[] =
    "slice HIP stores whole vectors past the row end, so a dense destination is written out of "
    "bounds";

TEST_P(SliceTest, Correctness) {
    const NdConfig cfg = GetParam().cfg;
    const SliceParams p = GetParam().op;
    if (p.layout == SliceLayout::Planar) GTEST_SKIP() << kPlanarSkip;
    if (p.kind == SliceKind::DensePadded && cfg.backend == RPP_HIP_BACKEND)
        GTEST_SKIP() << kHipDenseSkip;
    dispatch_dtype<DType::U8, DType::F32>(
        cfg.dtypeIn, [&](auto tag) { run_slice<Element<decltype(tag)>>(cfg, p); });
}

// U8 and F32 are the conversions the header documents. Rank 2 has no channel axis, so it is planar
// only. PaddedTail is packed-only.
std::vector<NdWithParams<SliceParams>> slice_configs() {
    std::vector<NdWithParams<SliceParams>> out;
    // slice_extents() supplies the extents, so the shape axis is not varied.
    for (const NdConfig& cfg :
         make_nd_configs({DType::U8, DType::F32}, {2, 3, 4}, {NdShape::VectorAligned}))
        for (SliceLayout layout : {SliceLayout::Planar, SliceLayout::Packed}) {
            if (cfg.nDim == 2 && layout == SliceLayout::Packed) continue;
            for (SliceKind kind : {SliceKind::Inside, SliceKind::Padded, SliceKind::PaddedTail,
                                   SliceKind::DensePadded}) {
                if (kind == SliceKind::PaddedTail && layout != SliceLayout::Packed) continue;
                out.push_back({cfg, SliceParams{layout, kind}});
            }
        }
    return out;
}

INSTANTIATE_TEST_SUITE_P(Misc_Geometric, SliceTest, ::testing::ValuesIn(slice_configs()),
                         nd_op_config_name<SliceParams>);

// Full name:
// Misc_Geometric/SliceNegativeTest.Negative/<Backend>_U8toU8_<Rank>_<Layout>_<Fault>_<Shape> (3D
// and 4D are numDims 4 and 5; as above, the shape token is the nominal rank shape).
class SliceNegativeTest : public SkipListTest<NdWithParams<SliceNegativeParams>> {};

TEST_P(SliceNegativeTest, Negative) {
    const auto& p = GetParam();
    run_slice_negative(p.cfg, p.op);
}

// Descriptor validation does not depend on the dtype or the spatial extents, so one dtype and one
// shape. Both layouts take the rank faults; FiveChannels is only built for the backend's
// fixed-channel layout, so no case has to be skipped at run time.
std::vector<NdWithParams<SliceNegativeParams>> slice_negative_configs() {
    std::vector<NdWithParams<SliceNegativeParams>> out;
    for (const NdConfig& cfg : make_nd_configs({DType::U8}, {3, 4}, {NdShape::VectorAligned}))
        for (SliceLayout layout : {SliceLayout::Planar, SliceLayout::Packed}) {
            const bool fixedChannels = layout == fixed_channel_layout(cfg.backend);
            for (SliceFault fault : {SliceFault::OtherRankLayout, SliceFault::DstRankMismatch,
                                     SliceFault::FiveChannels}) {
                if (fault == SliceFault::FiveChannels && !fixedChannels) continue;
                out.push_back({cfg, SliceNegativeParams{layout, fault}});
            }
        }
    return out;
}

INSTANTIATE_TEST_SUITE_P(Misc_Geometric, SliceNegativeTest,
                         ::testing::ValuesIn(slice_negative_configs()),
                         nd_op_config_name<SliceNegativeParams>);
