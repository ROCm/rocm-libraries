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

// Contract of the pointwise driver: every width, ROI placement and layout writes exactly the ROI,
// packed at the dst origin, and nothing else. One public op stands in for each driver path.

#include <gtest/gtest.h>
#include <rpp/rpp.h>

#include <cstring>
#include <vector>

#include "framework/backend_memory.hpp"
#include "framework/compare.hpp"
#include "framework/config_param.hpp"
#include "framework/dtype.hpp"
#include "framework/skip_list.hpp"
#include "framework/tensor_setup.hpp"
#include "framework/tolerance.hpp"
#include "reference/brightness_ref.hpp"
#include "reference/gamma_correction_ref.hpp"
#include "reference/posterize_ref.hpp"

using namespace rpptest;

namespace {

// Path               Stand-in    Driver hook
// Float              brightness  none (widen to float, apply, narrow)
// Byte               posterize   HostByteOp
// Lut                gamma       HostByteLut, HipByteLut
enum class Path { Float, Byte, Lut };

struct PathParam {
    Path path;
    std::string name() const {
        return path == Path::Float ? "float" : path == Path::Byte ? "byte" : "lut";
    }
};

constexpr float kAlpha = 1.75f, kBeta = 50.0f, kGamma = 1.9f;
constexpr Rpp8u kLevelBits = 3;
constexpr unsigned char kSentinel = 0xA5;
// Offset of the partial ROI. It ends on the source's last row and column.
constexpr Rpp32u kRoiX = 3, kRoiY = 2;

// Parameter tensors, one value per image.
struct OpParams {
    OpParams(RppBackend backend, Rpp32u n)
        : alpha(backend, n), beta(backend, n), gamma(backend, n), levelBits(backend, n) {
        for (Rpp32u i = 0; i < n; ++i) {
            alpha[i] = kAlpha;
            beta[i] = kBeta;
            gamma[i] = kGamma;
            levelBits[i] = kLevelBits;
        }
    }
    PinnedArray<Rpp32f> alpha, beta, gamma;
    PinnedArray<Rpp8u> levelBits;
};

RppStatus run_path(Path path, void* src, RpptDesc& sd, void* dst, RpptDesc& dd, OpParams& p,
                   RpptROI* roi, RpptRoiType type, const RppHandle& handle, RppBackend backend) {
    switch (path) {
        case Path::Float:
            return rppt_brightness(src, &sd, dst, &dd, p.alpha.data(), p.beta.data(), roi, type,
                                   handle.get(), backend);
        case Path::Byte:
            return rppt_posterize(src, &sd, dst, &dd, p.levelBits.data(), roi, type, handle.get(),
                                  backend);
        default:
            return rppt_gamma_correction(src, &sd, dst, &dd, p.gamma.data(), roi, type,
                                         handle.get(), backend);
    }
}

template <typename T>
void run_reference(Path path, const T* src, const RpptDesc& sd, T* dst, const RpptDesc& dd,
                   DType dt, const RpptROI* roi) {
    switch (path) {
        case Path::Float:
            brightness_reference<T>(src, sd, dst, dd, dt, roi, XYWH, kAlpha, kBeta);
            break;
        case Path::Byte:
            posterize_reference<T>(src, sd, dst, dd, dt, roi, XYWH, kLevelBits);
            break;
        default:
            gamma_correction_reference<T>(src, sd, dst, dd, dt, roi, XYWH, kGamma);
            break;
    }
}

// Elements outside the ROI's output, row padding included, must still hold the sentinel.
template <typename T>
::testing::AssertionResult untouched_outside_roi(const std::vector<T>& actual, const RpptDesc& sd,
                                                 const RpptDesc& dd, const RpptROI* roi) {
    std::vector<bool> written(actual.size(), false);
    for_each_roi_io(sd, dd, roi, XYWH,
                    [&](Rpp32u, Rpp32u, Rpp32u, Rpp32u, std::size_t, std::size_t dstIdx) {
                        written[dstIdx] = true;
                    });
    T sentinel;
    std::memset(&sentinel, kSentinel, sizeof(T));
    for (std::size_t i = 0; i < actual.size(); ++i)
        if (!written[i] && std::memcmp(&actual[i], &sentinel, sizeof(T)) != 0)
            return ::testing::AssertionFailure() << "wrote outside the ROI at element " << i;
    return ::testing::AssertionSuccess();
}

// cfg.size is {batch, ROI height, widest ROI}; every width up to the widest runs.
template <typename T>
void run_contract(const TestConfig& cfg, Path path) {
    const Rpp32u n = cfg.size.n, roiH = cfg.size.h;
    const bool partial = cfg.roi == Roi::Partial;
    // More than one thread so that a single tall image is split into rows.
    RppHandle handle(cfg.backend, n, 4);
    OpParams params(cfg.backend, n);
    PinnedArray<RpptROI> roi(cfg.backend, n);

    for (Rpp32u roiW = 1; roiW <= cfg.size.w; ++roiW) {
        // Dense rows let a sanitizer see overruns; padded rows let the sentinel see them.
        for (bool pad : {false, true}) {
            SCOPED_TRACE("width " + std::to_string(roiW) + (pad ? ", padded" : ", dense"));
            const Rpp32u h = roiH + (partial ? kRoiY : 0), w = roiW + (partial ? kRoiX : 0);
            RpptDesc sd = make_descriptor({n, static_cast<Rpp32u>(channels_of(cfg.layoutIn)), h, w},
                                          cfg.dtype, cfg.layoutIn, pad);
            RpptDesc dd =
                make_descriptor({n, static_cast<Rpp32u>(channels_of(cfg.layoutOut)), h, w},
                                cfg.dtype, cfg.layoutOut, pad);

            std::vector<RpptROI> xywh(n);
            for (Rpp32u i = 0; i < n; ++i) {
                xywh[i].xywhROI = {
                    {partial ? static_cast<int>(kRoiX) : 0, partial ? static_cast<int>(kRoiY) : 0},
                    static_cast<int>(roiW),
                    static_cast<int>(roiH)};
                // The partial ROI is handed over as LTRB, covering that conversion too.
                roi[i] = partial ? to_ltrb(xywh[i]) : xywh[i];
            }

            std::vector<T> input(element_count(sd)), actual(element_count(dd));
            std::vector<T> golden(element_count(dd));
            fill_input<T>(input.data(), input.size(), cfg.dtype);
            std::memset(golden.data(), kSentinel, golden.size() * sizeof(T));
            run_reference<T>(path, input.data(), sd, golden.data(), dd, cfg.dtype, xywh.data());

            DeviceTensor src(cfg.backend, byte_size(sd, cfg.dtype));
            DeviceTensor dst(cfg.backend, byte_size(dd, cfg.dtype));
            src.write(input.data(), byte_size(sd, cfg.dtype));
            std::memset(actual.data(), kSentinel, actual.size() * sizeof(T));
            dst.write(actual.data(), byte_size(dd, cfg.dtype));

            ASSERT_EQ(run_path(path, src.ptr(), sd, dst.ptr(), dd, params, roi.data(),
                               partial ? LTRB : XYWH, handle, cfg.backend),
                      RPP_SUCCESS);
            handle.sync();
            dst.read(actual.data(), byte_size(dd, cfg.dtype));

            // compare_roi addresses one descriptor, so compare through dd with a dst-origin ROI.
            std::vector<RpptROI> output(xywh);
            for (RpptROI& r : output) r.xywhROI.xy = {0, 0};
            ASSERT_TRUE(compare_roi<T>(actual.data(), golden.data(), dd, output.data(), XYWH,
                                       kRoundingTolerance(cfg.dtype)));
            ASSERT_TRUE(untouched_outside_roi(actual, sd, dd, xywh.data()));
        }
    }
}

}  // namespace

// Full name:
// Core_Driver/PointwiseDriverTest.Contract/<Backend>_<DType>to<DType>_<Layout>_<Roi>_<Size>_<Path>
class PointwiseDriverTest : public SkipListTest<WithParams<PathParam>> {};

TEST_P(PointwiseDriverTest, Contract) {
    const auto& p = GetParam();
    dispatch_dtype<DType::U8, DType::F16, DType::F32, DType::I8>(
        p.cfg.dtype, [&](auto tag) { run_contract<Element<decltype(tag)>>(p.cfg, p.op.path); });
}

INSTANTIATE_TEST_SUITE_P(
    Core_Driver, PointwiseDriverTest,
    ::testing::ValuesIn(with_params<PathParam>(
        // One tall image (rows split across threads) and a small batch (images split).
        make_configs(presets::kDefaultDTypes, presets::kLayoutsFullConv, {Roi::Full, Roi::Partial},
                     {Size{1, 24, 97}, Size{3, 5, 97}}),
        {PathParam{Path::Float}, PathParam{Path::Byte}, PathParam{Path::Lut}})),
    op_config_name<PathParam>);
