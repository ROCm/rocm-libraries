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

#include <cmath>
#include <string>
#include <vector>

#include "framework/backend_memory.hpp"
#include "framework/compare.hpp"
#include "framework/config_param.hpp"
#include "framework/nd_config_param.hpp"
#include "framework/skip_list.hpp"
#include "framework/tensor_setup.hpp"
#include "reference/normalize_ref.hpp"

using namespace rpptest;

namespace {

struct NormalizeParams {
    Rpp32u axisMask;    // bit i set => axis i is reduced
    Rpp8u computeMode;  // bit 0 => compute mean, bit 1 => compute stddev, 0 => caller-supplied
    std::string name() const {
        return "axis" + std::to_string(axisMask) + "_cms" + std::to_string(computeMode);
    }
};

// Non-trivial scale/shift so a kernel that drops either is caught.
constexpr Rpp32f kScale = 1.5f;
constexpr Rpp32f kShift = 0.25f;

// Caller-supplied mean/stddev for the modes that do not compute them. Deterministic, and
// the stddev is always non-zero so the reference never divides by zero.
Rpp32f supplied_mean(std::size_t i) {
    return 0.25f * static_cast<Rpp32f>(i % 7);
}
Rpp32f supplied_stddev(std::size_t i) {
    return 1.0f + 0.5f * static_cast<Rpp32f>(i % 3);
}

// The golden accumulates in double; the kernel reduces in float (and stores half for F16).
Bound normalize_tolerance(DType out) {
    return out == DType::F16 ? Bound{2e-2, 4e-3} : Bound{1e-4, 1e-5};
}

// Counts the written-back statistics that differ from the reference. Written so that a NaN on
// either side counts as a mismatch.
std::size_t count_wrong_written_back(const Rpp32f* actual, const std::vector<Rpp32f>& golden) {
    std::size_t wrong = 0;
    for (std::size_t i = 0; i < golden.size(); ++i) {
        const double diff = std::abs(static_cast<double>(actual[i]) - golden[i]);
        const double tolerance = 1e-4 + 1e-3 * std::abs(static_cast<double>(golden[i]));
        if (!(diff <= tolerance)) ++wrong;
    }
    return wrong;
}

template <typename Tin, typename Tout>
void run_normalize(const NdConfig& cfg, const NormalizeParams& p) {
    const NdDims dims = nd_extents(cfg);

    // Descriptors are device-addressable for HIP: the ND kernels read dims/strides on device.
    GenericDescriptor srcDesc(cfg.backend, dims, cfg.dtypeIn);
    GenericDescriptor dstDesc(cfg.backend, dims, cfg.dtypeOut);

    const std::size_t count = generic_element_count(*srcDesc);
    const std::size_t srcBytes = generic_byte_size(*srcDesc, cfg.dtypeIn);
    const std::size_t dstBytes = generic_byte_size(*dstDesc, cfg.dtypeOut);

    const auto paramDims = normalize_param_dims(dims, p.axisMask);
    const Rpp32u paramSize = normalize_param_size(paramDims);
    const std::size_t paramCount = static_cast<std::size_t>(paramSize) * dims[0];

    PinnedArray<Rpp32f> mean(cfg.backend, paramCount);
    PinnedArray<Rpp32f> stdDev(cfg.backend, paramCount);
    for (std::size_t i = 0; i < paramCount; ++i) {
        mean[i] = supplied_mean(i);
        stdDev[i] = supplied_stddev(i);
    }
    const std::vector<Rpp32u> roiVec = make_nd_roi_tensor(dims);
    PinnedArray<Rpp32u> roi(cfg.backend, roiVec.size());
    for (std::size_t i = 0; i < roiVec.size(); ++i) roi[i] = roiVec[i];

    std::vector<Tin> input(count);
    std::vector<Tout> golden(count), actual(count);
    std::vector<Rpp32f> goldenStdDev, goldenMean;
    fill_input_nd<Tin>(input.data(), *srcDesc, cfg.dtypeIn);
    normalize_reference<Tin, Tout>(input.data(), golden.data(), *srcDesc, *dstDesc, cfg.dtypeOut,
                                   p.axisMask, mean.data(), stdDev.data(), p.computeMode, kScale,
                                   kShift, &goldenStdDev, &goldenMean);

    DeviceTensor src(cfg.backend, srcBytes), dst(cfg.backend, dstBytes);
    src.write(input.data(), srcBytes);

    RppHandle handle(cfg.backend, dims[0]);
    ASSERT_EQ(rppt_normalize(src.ptr(), srcDesc.get(), dst.ptr(), dstDesc.get(), p.axisMask,
                             mean.data(), stdDev.data(), p.computeMode, kScale, kShift, roi.data(),
                             handle.get(), cfg.backend),
              RPP_SUCCESS);

    handle.sync();  // drain the op's stream before copying results back
    dst.read(actual.data(), dstBytes);

    EXPECT_TRUE(compare_nd<Tout>(actual.data(), golden.data(), *dstDesc,
                                 normalize_tolerance(cfg.dtypeOut)));

    // A computed stddev is written back to the caller's buffer as the raw value, not as the
    // internal scale / stddev multiplier; a computed mean is written back to meanTensor.
    if (p.computeMode & 2)
        EXPECT_EQ(count_wrong_written_back(stdDev.data(), goldenStdDev), 0u)
            << "stdDevTensor does not hold the computed stddev";
    if (p.computeMode & 1)
        EXPECT_EQ(count_wrong_written_back(mean.data(), goldenMean), 0u)
            << "meanTensor does not hold the computed mean";
}

// Representative reduction masks per rank: innermost axis only, every axis, and one mixed
// mask. These are the three distinct param-tensor shapes (per-element, scalar, partial).
std::vector<Rpp32u> masks_for(Rpp32u nDim) {
    switch (nDim) {
        case 2:
            return {2, 3, 1};
        case 3:
            return {4, 7, 6};
        case 4:
            return {8, 15, 12};
        default:
            return {1};
    }
}

// axisMask validity depends on the rank, so the grid is built rank by rank rather than as a
// flat cross product.
std::vector<NdWithParams<NormalizeParams>> normalize_grid() {
    // rppt_normalize only implements matching src/dst dtypes; a mismatched pair returns
    // RPP_SUCCESS without writing the output.
    const std::vector<DTypeConv> convs = {{DType::U8, DType::U8},
                                          {DType::I8, DType::I8},
                                          {DType::F16, DType::F16},
                                          {DType::F32, DType::F32}};
    std::vector<NdWithParams<NormalizeParams>> grid;
    for (Rpp32u nDim : {2u, 3u, 4u})
        for (const NdConfig& cfg :
             make_nd_configs(convs, {nDim}, {NdShape::VectorAligned, NdShape::Tail}))
            for (Rpp32u axisMask : masks_for(nDim))
                for (Rpp8u mode : {0, 1, 2, 3})
                    grid.push_back({cfg, NormalizeParams{axisMask, mode}});
    return grid;
}

// Which axes the ROI leaves at full extent. The fold decision is per axis pair: axes 0,1 fold only
// when axis 1 is full, axes 1,2 only when axis 2 is. This selects the folded or strided reduction.
enum class RoiAxes {
    All,        // every axis cropped: neither pair folds
    InnerFull,  // innermost axis full: axes 1,2 fold, axes 0,1 do not
    MidFull,    // middle axis full: axes 0,1 fold, axes 1,2 do not
    OuterOnly,  // only the outermost axis cropped: both pairs fold, begin still applies
};

const char* roi_axes_name(RoiAxes variant) {
    switch (variant) {
        case RoiAxes::All:
            return "_CropAll";
        case RoiAxes::InnerFull:
            return "_InnerFull";
        case RoiAxes::MidFull:
            return "_MidFull";
        case RoiAxes::OuterOnly:
            return "_OuterOnly";
    }
    return "";
}

bool axis_is_full(Rpp32u axis, Rpp32u nDim, RoiAxes variant) {
    switch (variant) {
        case RoiAxes::All:
            return false;
        case RoiAxes::InnerFull:
            return axis == nDim - 1;
        case RoiAxes::MidFull:
            return axis == 1;
        case RoiAxes::OuterOnly:
            return axis >= 1;
    }
    return false;
}

struct NormalizeRoiParams {
    Rpp32u axisMask;
    RpptLayout layout;
    bool offset;  // ROI starts inside the tensor rather than at the origin
    RoiAxes variant;
    std::string name() const {
        return "axis" + std::to_string(axisMask) +
               (layout == RpptLayout::NHWC ? "_NHWC" : "_NCHW") +
               (offset ? "_OffsetRoi" : "_OriginRoi") + roi_axes_name(variant);
    }
};

// A ROI smaller than the tensor on the axes the variant crops. An axis left at full extent makes
// its pair foldable and starts at 0, so begin + length stays in bounds.
void partial_roi(const NdDims& dims, bool offset, RoiAxes variant, std::vector<Rpp32u>& begin,
                 std::vector<Rpp32u>& length) {
    const Rpp32u nDim = nd_rank(dims);
    begin.assign(nDim, 0);
    length.assign(nDim, 0);
    for (Rpp32u a = 0; a < nDim; ++a) {
        const bool full = axis_is_full(a, nDim, variant);
        begin[a] = (full || !offset) ? 0 : 1;
        length[a] = full ? dims[a + 1] : dims[a + 1] - 2;
    }
}

// The kernel writes the ROI's output at the destination origin. The reference normalizes the
// cropped ROI as a tensor of its own.
void run_normalize_partial_roi(const NdConfig& cfg, const NormalizeRoiParams& p) {
    constexpr Rpp8u kComputeMeanStddev = 3;
    const NdDims dims = nd_extents(cfg);
    const Rpp32u nDim = nd_rank(dims);
    std::vector<Rpp32u> begin, length;
    partial_roi(dims, p.offset, p.variant, begin, length);
    NdDims roiDims{dims[0]};
    roiDims.insert(roiDims.end(), length.begin(), length.end());

    GenericDescriptor srcDesc(cfg.backend, dims, DType::F32, p.layout);
    GenericDescriptor dstDesc(cfg.backend, dims, DType::F32, p.layout);
    GenericDescriptor roiDesc(cfg.backend, roiDims, DType::F32, p.layout);
    const std::size_t count = generic_element_count(*srcDesc);
    const std::size_t roiCount = generic_element_count(*roiDesc);

    std::vector<Rpp32f> input(count), cropped(roiCount), golden(roiCount), actual(count),
        actualRoi(roiCount);
    fill_input_nd<Rpp32f>(input.data(), *srcDesc, DType::F32);
    for_each_nd_coord(*roiDesc, [&](const NdDims& coord) {
        NdDims srcCoord = coord;
        for (Rpp32u a = 0; a < nDim; ++a) srcCoord[a + 1] += begin[a];
        cropped[nd_offset(*roiDesc, coord)] = input[nd_offset(*srcDesc, srcCoord)];
    });

    const std::size_t paramCount =
        static_cast<std::size_t>(normalize_param_size(normalize_param_dims(roiDims, p.axisMask))) *
        dims[0];
    PinnedArray<Rpp32f> mean(cfg.backend, paramCount), stdDev(cfg.backend, paramCount);
    std::vector<Rpp32f> refMean(paramCount), refStdDev(paramCount), goldenMean, goldenStdDev;
    normalize_reference<Rpp32f, Rpp32f>(
        cropped.data(), golden.data(), *roiDesc, *roiDesc, DType::F32, p.axisMask, refMean.data(),
        refStdDev.data(), kComputeMeanStddev, kScale, kShift, &goldenStdDev, &goldenMean);

    std::vector<Rpp32u> roiVec;
    for (Rpp32u n = 0; n < dims[0]; ++n) {
        roiVec.insert(roiVec.end(), begin.begin(), begin.end());
        roiVec.insert(roiVec.end(), length.begin(), length.end());
    }
    PinnedArray<Rpp32u> roi(cfg.backend, roiVec.size());
    for (std::size_t i = 0; i < roiVec.size(); ++i) roi[i] = roiVec[i];

    DeviceTensor src(cfg.backend, count * sizeof(Rpp32f)), dst(cfg.backend, count * sizeof(Rpp32f));
    src.write(input.data(), count * sizeof(Rpp32f));
    RppHandle handle(cfg.backend, dims[0]);
    ASSERT_EQ(rppt_normalize(src.ptr(), srcDesc.get(), dst.ptr(), dstDesc.get(), p.axisMask,
                             mean.data(), stdDev.data(), kComputeMeanStddev, kScale, kShift,
                             roi.data(), handle.get(), cfg.backend),
              RPP_SUCCESS);
    handle.sync();
    dst.read(actual.data(), count * sizeof(Rpp32f));
    for_each_nd_coord(*roiDesc, [&](const NdDims& coord) {
        actualRoi[nd_offset(*roiDesc, coord)] = actual[nd_offset(*dstDesc, coord)];
    });

    EXPECT_TRUE(compare_nd<Rpp32f>(actualRoi.data(), golden.data(), *roiDesc,
                                   normalize_tolerance(DType::F32)));
    // The computed statistics of the cropped ROI are written back on the same fold paths.
    EXPECT_EQ(count_wrong_written_back(stdDev.data(), goldenStdDev), 0u)
        << "stdDevTensor does not hold the computed stddev";
    EXPECT_EQ(count_wrong_written_back(mean.data(), goldenMean), 0u)
        << "meanTensor does not hold the computed mean";
}

// HOST F32 2D and 3D. Every reduction mask runs with every axis cropped; the variants that leave an
// axis at full extent run only for the masks that read the fold flags (2D: 3, 3D: 3, 6 and 7). 2D
// ROIs start at the origin: the 2D path does not apply the ROI begin.
std::vector<NdWithParams<NormalizeRoiParams>> normalize_partial_roi_grid() {
    std::vector<NdWithParams<NormalizeRoiParams>> grid;
    for (Rpp32u nDim : {2u, 3u})
        for (NdShape shape : {NdShape::VectorAligned, NdShape::Tail}) {
            const NdConfig cfg{RPP_HOST_BACKEND, DType::F32, DType::F32, nDim, shape};
            for (Rpp32u axisMask = 1; axisMask < (1u << nDim); ++axisMask)
                for (RpptLayout layout : {RpptLayout::NCHW, RpptLayout::NHWC})
                    for (bool offset : {false, true})
                        for (RoiAxes variant : {RoiAxes::All, RoiAxes::InnerFull, RoiAxes::MidFull,
                                                RoiAxes::OuterOnly}) {
                            if (nDim == 2 && (offset || layout == RpptLayout::NHWC)) continue;
                            if (variant != RoiAxes::All && axisMask != 3 && axisMask != 6 &&
                                axisMask != 7)
                                continue;
                            // At rank 2 only axis 1 drives the fold, so MidFull and OuterOnly are
                            // the same ROI as InnerFull.
                            if (nDim == 2 &&
                                (variant == RoiAxes::MidFull || variant == RoiAxes::OuterOnly))
                                continue;
                            grid.push_back(
                                {cfg, NormalizeRoiParams{axisMask, layout, offset, variant}});
                        }
        }
    return grid;
}

}  // namespace

// Full name:
// Misc_Statistical/NormalizeTest.Correctness/<Backend>_<DTypeConv>_<Rank>_axis<M>_cms<C>_<Shape>
class NormalizeTest : public SkipListTest<NdWithParams<NormalizeParams>> {};

TEST_P(NormalizeTest, Correctness) {
    const NdConfig cfg = GetParam().cfg;
    const NormalizeParams p = GetParam().op;
    if (cfg.dtypeIn == DType::U8 && cfg.dtypeOut == DType::U8)
        run_normalize<Rpp8u, Rpp8u>(cfg, p);
    else if (cfg.dtypeIn == DType::I8 && cfg.dtypeOut == DType::I8)
        run_normalize<Rpp8s, Rpp8s>(cfg, p);
    else if (cfg.dtypeIn == DType::F16 && cfg.dtypeOut == DType::F16)
        run_normalize<Rpp16f, Rpp16f>(cfg, p);
    else if (cfg.dtypeIn == DType::F32 && cfg.dtypeOut == DType::F32)
        run_normalize<Rpp32f, Rpp32f>(cfg, p);
    else
        FAIL() << "unsupported dtype conversion for normalize";
}

INSTANTIATE_TEST_SUITE_P(Misc_Statistical, NormalizeTest, ::testing::ValuesIn(normalize_grid()),
                         nd_op_config_name<NormalizeParams>);

// Full name:
// Misc_Statistical/NormalizePartialRoiTest.Correctness/HOST_F32toF32_<Rank>_axis<M>_<Layout>_<Roi>_<Shape>
class NormalizePartialRoiTest : public SkipListTest<NdWithParams<NormalizeRoiParams>> {};

TEST_P(NormalizePartialRoiTest, Correctness) {
    run_normalize_partial_roi(GetParam().cfg, GetParam().op);
}

INSTANTIATE_TEST_SUITE_P(Misc_Statistical, NormalizePartialRoiTest,
                         ::testing::ValuesIn(normalize_partial_roi_grid()),
                         nd_op_config_name<NormalizeRoiParams>);
