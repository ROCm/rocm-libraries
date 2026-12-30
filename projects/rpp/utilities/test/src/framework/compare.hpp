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

#ifndef RPP_TEST_COMPARE_H
#define RPP_TEST_COMPARE_H

#include <gtest/gtest.h>
#include <rpp/rpp.h>

#include <cmath>
#include <cstddef>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

#include "framework/audio_setup.hpp"
#include "framework/intensity.hpp"
#include "framework/nd_config_param.hpp"
#include "framework/tensor_setup.hpp"
#include "framework/tolerance.hpp"
#include "framework/voxel_config_param.hpp"

// Comparators for every domain (image ROI, ND tensor, voxel box, audio, reduction array). They
// share the tolerance rule, mismatch accounting and failure message; only the element walk differs.

namespace rpptest {

// Mismatches beyond this many are counted but not listed; the count is always exact.
inline constexpr std::size_t kMaxReportedMismatches = 10;

// Accumulates the out-of-tolerance elements of one comparison and renders the verdict. The walk
// does not stop at the first mismatch, so the count separates a systematic break from one bad lane.
class Mismatches {
   public:
    explicit Mismatches(Bound bound) : bound_(bound) {}

    // `where` names the element, in whatever coordinate system the caller walks.
    void check(double actual, double reference, const std::string& where) {
        check(actual, reference, [&] { return where; });
    }

    // As above, naming the element only if it mismatches. For walks over many elements.
    template <typename Where>
    void check(double actual, double reference, const Where& where) {
        ++visited_;
        const double diff = std::fabs(actual - reference);
        const double tolerance = bound_(reference);
        if (diff <= tolerance) return;
        if (count_ < kMaxReportedMismatches)
            detail_ << "\n  at " << where() << ": actual=" << actual << " reference=" << reference
                    << " diff=" << diff << " tolerance=" << tolerance;
        ++count_;
    }

    ::testing::AssertionResult result() const {
        if (count_ == 0) return ::testing::AssertionSuccess();
        ::testing::AssertionResult failure = ::testing::AssertionFailure();
        failure << count_ << " of " << visited_ << " values exceeded tolerance:" << detail_.str();
        if (count_ > kMaxReportedMismatches)
            failure << "\n  ... (" << (count_ - kMaxReportedMismatches) << " more)";
        return failure;
    }

   private:
    Bound bound_;
    std::size_t count_ = 0;
    std::size_t visited_ = 0;
    std::ostringstream detail_;
};

// ---- coordinate rendering --------------------------------------------------

// Named axes, e.g. "n=1 c=2 row=3 col=4". Anonymous axes use bracket_coord below.
inline std::string named_coord(std::initializer_list<std::pair<const char*, std::size_t>> axes) {
    std::ostringstream out;
    const char* sep = "";
    for (const auto& [name, value] : axes) {
        out << sep << name << "=" << value;
        sep = " ";
    }
    return out.str();
}

// Positional axes, e.g. "[1,0,4,7]".
inline std::string bracket_coord(const NdDims& coord) {
    std::ostringstream out;
    out << "[";
    for (std::size_t axis = 0; axis < coord.size(); ++axis) out << (axis ? "," : "") << coord[axis];
    out << "]";
    return out.str();
}

// ---- image domain ----------------------------------------------------------

// Compares the destination ROI region only; what RPP leaves outside it is not documented.
template <typename T>
::testing::AssertionResult compare_roi(const T* actual, const T* reference, const RpptDesc& d,
                                       const RpptROI* roi, RpptRoiType roiType, Bound bound) {
    Mismatches mismatches(bound);
    for_each_roi_io(d, roi, roiType,
                    [&](Rpp32u n, Rpp32u c, Rpp32u j, Rpp32u i, std::size_t, std::size_t dstIdx) {
                        mismatches.check(
                            to_double(actual[dstIdx]), to_double(reference[dstIdx]), [&] {
                                return named_coord({{"n", n}, {"c", c}, {"row", j}, {"col", i}});
                            });
                    });
    return mismatches.result();
}

// Ops read the caller's ROI tensor and must leave it as it was.
inline ::testing::AssertionResult rois_unchanged(const RpptROI* after,
                                                 const std::vector<RpptROI>& before) {
    for (std::size_t i = 0; i < before.size(); ++i)
        if (std::memcmp(&after[i], &before[i], sizeof(RpptROI)) != 0)
            return ::testing::AssertionFailure() << "the op modified ROI " << i;
    return ::testing::AssertionSuccess();
}

// ---- ND (generic tensor) domain --------------------------------------------

// Compares the logical elements only -- padding slack is not data.
template <typename T>
::testing::AssertionResult compare_nd(const T* actual, const T* reference, const RpptGenericDesc& d,
                                      Bound bound) {
    Mismatches mismatches(bound);
    for_each_nd_coord(d, [&](const NdDims& coord) {
        const std::size_t i = nd_offset(d, coord);
        mismatches.check(to_double(actual[i]), to_double(reference[i]), bracket_coord(coord));
    });
    return mismatches.result();
}

// ---- voxel domain ----------------------------------------------------------

// Compares the ROI box's output region only -- the destination-origin block the op fills.
template <typename T>
::testing::AssertionResult compare_voxel_roi(const T* actual, const T* reference,
                                             const RpptGenericDesc& desc, const RpptROI3D* roi,
                                             Roi3D type, Bound bound) {
    Mismatches mismatches(bound);
    for_each_voxel_roi_io(
        desc, roi, type,
        [&](Rpp32u n, Rpp32u c, Rpp32u z, Rpp32u y, Rpp32u x, std::size_t, std::size_t idx) {
            mismatches.check(to_double(actual[idx]), to_double(reference[idx]),
                             named_coord({{"n", n}, {"c", c}, {"z", z}, {"y", y}, {"x", x}}));
        });
    return mismatches.result();
}

// ---- audio domain ----------------------------------------------------------

// Compares each sample's frames within its length only.
inline ::testing::AssertionResult compare_audio(const Rpp32f* actual, const Rpp32f* reference,
                                                const RpptDesc& d,
                                                const std::vector<Rpp32s>& lengths, Bound bound) {
    Mismatches mismatches(bound);
    for_each_audio_element(d, lengths, [&](Rpp32u n, Rpp32u t, Rpp32u c, std::size_t idx) {
        mismatches.check(actual[idx], reference[idx], named_coord({{"n", n}, {"t", t}, {"c", c}}));
    });
    return mismatches.result();
}

// Every element past a sample's length still holds kAudioSentinel. Opt-in: call it only where the
// op leaves padding alone (some kernels store whole vectors over the tail).
inline ::testing::AssertionResult compare_audio_padding(const Rpp32f* actual, const RpptDesc& d,
                                                        const std::vector<Rpp32s>& lengths) {
    Mismatches mismatches(Bound{});
    for_each_audio_padding(d, lengths, [&](Rpp32u n, std::size_t idx) {
        mismatches.check(actual[idx], kAudioSentinel,
                         named_coord({{"n", n}, {"offset", idx - n * d.strides.nStride}}));
    });
    return mismatches.result();
}

// Compares each sample's plane (spectrogram, mel filter bank) within its extent only.
inline ::testing::AssertionResult compare_audio_plane(const Rpp32f* actual, const Rpp32f* reference,
                                                      const RpptDesc& d,
                                                      const std::vector<AudioPlane>& planes,
                                                      Bound bound) {
    Mismatches mismatches(bound);
    for_each_audio_plane_element(d, planes, [&](Rpp32u n, Rpp32u row, Rpp32u col, std::size_t idx) {
        mismatches.check(actual[idx], reference[idx],
                         named_coord({{"n", n}, {"row", row}, {"col", col}}));
    });
    return mismatches.result();
}

// ---- reductions ------------------------------------------------------------

// TOut is the op's output element type (e.g. Rpp64u for U8 sum, Rpp32f for mean/stddev).
template <typename TOut>
::testing::AssertionResult compare_reduction(const TOut* actual, const std::vector<double>& golden,
                                             Bound bound) {
    Mismatches mismatches(bound);
    for (std::size_t i = 0; i < golden.size(); ++i)
        mismatches.check(to_double(actual[i]), golden[i], "[" + std::to_string(i) + "]");
    return mismatches.result();
}

}  // namespace rpptest

#endif  // RPP_TEST_COMPARE_H
