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

#ifndef RPP_TEST_DRIVER_CONTRACT_H
#define RPP_TEST_DRIVER_CONTRACT_H

#include <gtest/gtest.h>
#include <rpp/rpp.h>

#include <cstring>
#include <string>
#include <vector>

#include "framework/backend_memory.hpp"
#include "framework/compare.hpp"
#include "framework/config_param.hpp"
#include "framework/skip_list.hpp"
#include "framework/tensor_setup.hpp"
#include "framework/tolerance.hpp"

// Shared by the *DriverTest suites: every width, ROI placement and layout must write exactly the
// reference model's elements and nothing else.

namespace rpptest {

// Offset of the partial ROI. It ends on the source's last row and column.
constexpr Rpp32u kRoiX = 3, kRoiY = 2;

// The largest vector step is 32 pixels: every tail of a first step, then either side of the second
// and third.
inline std::vector<Rpp32u> contract_widths() {
    std::vector<Rpp32u> widths;
    for (Rpp32u w = 1; w <= 34; ++w) widths.push_back(w);
    for (Rpp32u w : {63u, 64u, 65u, 66u, 95u, 96u, 97u}) widths.push_back(w);
    return widths;
}

// Filling two expected buffers differently tells apart the elements the reference writes.
template <typename T>
std::vector<T> sentinel_buffer(std::size_t count, unsigned char byte = 0xA5) {
    std::vector<T> v(count);
    std::memset(static_cast<void*>(v.data()), byte, count * sizeof(T));
    return v;
}

// golden and other are the reference run over sentinel_buffers of different bytes. Elements they
// agree on were written and must match; all others must still hold golden's sentinel.
template <typename T>
::testing::AssertionResult check_contract(const std::vector<T>& actual,
                                          const std::vector<T>& golden, const std::vector<T>& other,
                                          Bound bound) {
    Mismatches mismatches(bound);
    for (std::size_t i = 0; i < golden.size(); ++i) {
        if (std::memcmp(&golden[i], &other[i], sizeof(T)) == 0)
            mismatches.check(to_double(actual[i]), to_double(golden[i]),
                             [&] { return "element " + std::to_string(i); });
        else if (std::memcmp(&actual[i], &golden[i], sizeof(T)) != 0)
            return ::testing::AssertionFailure() << "wrote outside the output at element " << i;
    }
    return mismatches.result();
}

struct Extent {
    Rpp32u w, h;
};

inline Extent roi_extent(Rpp32u w, Rpp32u h) {
    return {w, h};
}

// One image call: the op reads src through sd and writes dst through dd.
struct ImageCall {
    void* src;
    void* src2;  // a second input of the same shape, for two-source ops: fill_input salt 1
    RpptDesc* sd;
    void* dst;
    RpptDesc* dd;
    RpptROI* roi;
    RpptRoiType roiType;
    Extent out;  // output size, the same for every image
    rppHandle_t handle;
    RppBackend backend;
};

// cfg.size is {batch, ROI height, unused}; the width comes from contract_widths().
//   op(const ImageCall&) -> RppStatus
//   reference(const T* src, sd, T* dst, dd, const RpptROI* xywh, Extent out)
//   extent(roiW, roiH) -> Extent of each output image
template <typename T, typename Op, typename Reference, typename ExtentFn>
void run_image_contract(const TestConfig& cfg, Bound bound, const Op& op,
                        const Reference& reference, const ExtentFn& extent) {
    const Rpp32u n = cfg.size.n, roiH = cfg.size.h;
    const bool partial = cfg.roi == Roi::Partial;
    const Rpp32u x0 = partial ? kRoiX : 0, y0 = partial ? kRoiY : 0;
    // More than one thread so that a single tall image is split into rows.
    RppHandle handle(cfg.backend, n, 4);
    PinnedArray<RpptROI> roi(cfg.backend, n);

    for (Rpp32u roiW : contract_widths()) {
        // Dense rows let a sanitizer see overruns; padded rows let the sentinel see them.
        for (bool pad : {false, true}) {
            SCOPED_TRACE("width " + std::to_string(roiW) + (pad ? ", padded" : ", dense"));
            const Extent out = extent(roiW, roiH);
            const Rpp32u h = roiH + y0, w = roiW + x0;
            RpptDesc sd = make_descriptor({n, static_cast<Rpp32u>(channels_of(cfg.layoutIn)), h, w},
                                          cfg.dtype, cfg.layoutIn, pad);
            RpptDesc dd = make_descriptor({n, static_cast<Rpp32u>(channels_of(cfg.layoutOut)),
                                           std::max(h, out.h), std::max(w, out.w)},
                                          cfg.dtypeOut, cfg.layoutOut, pad);

            std::vector<RpptROI> xywh(n);
            for (Rpp32u i = 0; i < n; ++i) {
                xywh[i].xywhROI = {{static_cast<int>(x0), static_cast<int>(y0)},
                                   static_cast<int>(roiW),
                                   static_cast<int>(roiH)};
                // The partial ROI is handed over as LTRB, covering that conversion too.
                roi[i] = partial ? to_ltrb(xywh[i]) : xywh[i];
            }

            std::vector<T> input(element_count(sd));
            fill_input<T>(input.data(), input.size(), cfg.dtype);
            std::vector<T> input2(element_count(sd));
            fill_input<T>(input2.data(), input2.size(), cfg.dtype, /*salt=*/1);
            std::vector<T> golden = sentinel_buffer<T>(element_count(dd));
            std::vector<T> other = sentinel_buffer<T>(element_count(dd), 0x5A);
            reference(input.data(), sd, golden.data(), dd, xywh.data(), out);
            reference(input.data(), sd, other.data(), dd, xywh.data(), out);

            DeviceTensor src(cfg.backend, byte_size(sd, cfg.dtype));
            DeviceTensor dst(cfg.backend, byte_size(dd, cfg.dtypeOut));
            src.write(input.data(), byte_size(sd, cfg.dtype));
            DeviceTensor src2(cfg.backend, byte_size(sd, cfg.dtype));
            src2.write(input2.data(), byte_size(sd, cfg.dtype));
            std::vector<T> actual = sentinel_buffer<T>(element_count(dd));
            dst.write(actual.data(), byte_size(dd, cfg.dtypeOut));

            ASSERT_EQ(op(ImageCall{src.ptr(), src2.ptr(), &sd, dst.ptr(), &dd, roi.data(),
                                   partial ? LTRB : XYWH, out, handle.get(), cfg.backend}),
                      RPP_SUCCESS);
            handle.sync();
            dst.read(actual.data(), byte_size(dd, cfg.dtypeOut));
            ASSERT_TRUE(check_contract(actual, golden, other, bound));
        }
    }
}

template <typename T, typename Op, typename Reference>
void run_image_contract(const TestConfig& cfg, Bound bound, const Op& op,
                        const Reference& reference) {
    run_image_contract<T>(cfg, bound, op, reference, roi_extent);
}

// A driver path: the public op standing in for it.
struct PathParam {
    int path;
    const char* label;
    std::string name() const {
        return label;
    }
};

// Per-image parameter tensor holding the same value(s) for every image.
template <typename V>
struct Params {
    PinnedArray<V> array;
    Params(RppBackend backend, std::size_t count, V value) : array(backend, count) {
        for (std::size_t i = 0; i < count; ++i) array[i] = value;
    }
    V* data() {
        return array.data();
    }
};

// One tall image (rows split across threads) and a small batch (images split).
inline const std::vector<Size> kContractSizes{{1, 24, 97}, {3, 5, 97}};

}  // namespace rpptest

#endif  // RPP_TEST_DRIVER_CONTRACT_H
