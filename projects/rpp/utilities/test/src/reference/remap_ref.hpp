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

#ifndef RPP_TEST_REMAP_REF_H
#define RPP_TEST_REMAP_REF_H

#include <rpp/rpp.h>

#include <cstddef>

#include "framework/config_param.hpp"
#include "framework/geometric.hpp"
#include "framework/intensity.hpp"
#include "framework/interpolation.hpp"
#include "framework/tensor_setup.hpp"

namespace rpptest {

/*
Reference model: remap

RPP op
  rppt_remap   (Image / Geometric augmentation)

Description
  Per-pixel resampling driven by two lookup tables: for output pixel (i,j) the
  source column is colRemapTable(i,j) and the source row is rowRemapTable(i,j),
  as absolute image coordinates. The source is sampled with the requested
  interpolation and per-type round-to-nearest quantization.

  The walk is written here rather than using geometric_reference() because the
  table descriptor differs from the image descriptor.

Expression
  dst(x, y) = src( colRemapTable(x, y), rowRemapTable(x, y) )

Notes
  The public header states neither the coordinate frame nor the boundary
  handling. The model uses absolute coordinates, bounded by the ROI rectangle
  [x0,x0+roiW) x [y0,y0+roiH), with samples outside it reading the type's
  black.
*/
template <typename T>
void remap_reference(const T* src, const RpptDesc& sd, T* dst, const RpptDesc& dd, DType dt,
                     const Rpp32f* rowRemapTable, const Rpp32f* colRemapTable, const RpptDesc& td,
                     const RpptROI* roi, RpptRoiType roiType, RpptInterpolationType interp) {
    const double border = dtype_black(dt);
    for_each_roi_plane(
        sd, dd, roi, roiType,
        [&](Rpp32u n, const RoiBounds& b, Rpp32u, std::size_t srcBase, std::size_t dstBase) {
            const int rx0 = static_cast<int>(b.x0), ry0 = static_cast<int>(b.y0);
            const int rx1 = rx0 + static_cast<int>(b.w), ry1 = ry0 + static_cast<int>(b.h);
            const std::size_t tblBase = plane_base(td, n, 0);
            for (Rpp32u j = 0; j < b.h; ++j)
                for (Rpp32u i = 0; i < b.w; ++i) {
                    const std::size_t tblIdx = plane_index(td, tblBase, j, i);
                    const double sx = colRemapTable[tblIdx];
                    const double sy = rowRemapTable[tblIdx];
                    const double v =
                        sample(src, sd, srcBase, sx, sy, rx0, ry0, rx1, ry1, interp, border);
                    dst[plane_index(dd, dstBase, j, i)] =
                        from_double<T>(stored_sample(v, dt, interp));
                }
        });
}

}  // namespace rpptest

#endif  // RPP_TEST_REMAP_REF_H
