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

// Voxel pointwise driver stand-in: fused_multiply_add_scalar (F32 only).
#include <gtest/gtest.h>
#include <rpp/rpp.h>

#include <vector>

#include "framework/driver_contract.hpp"
#include "framework/voxel_config_param.hpp"
#include "reference/arithmetic_scalar_ref.hpp"

using namespace rpptest;

// Full name:
// Core_Driver/VoxelPointwiseDriverTest.Contract/<Backend>_F32toF32_<Layout>_<Roi>_<Roi3DType>_<Shape>
class VoxelPointwiseDriverTest : public SkipListTest<VoxelConfig> {};

TEST_P(VoxelPointwiseDriverTest, Contract) {
    const VoxelConfig cfg = GetParam();
    const bool partial = cfg.roi == Roi::Partial;
    const int x0 = partial ? 3 : 0, y0 = partial ? 2 : 0, z0 = partial ? 1 : 0;
    const Rpp32u n = cfg.size.n;
    RppHandle handle(cfg.backend, n, 4);
    Params<Rpp32f> mul(cfg.backend, n, 2.5f), add(cfg.backend, n, -0.75f);
    PinnedArray<RpptROI3D> roi(cfg.backend, n);

    for (Rpp32u roiW : contract_widths()) {
        SCOPED_TRACE("width " + std::to_string(roiW));
        const VoxelSize size{n, cfg.size.d + z0, cfg.size.h + y0, roiW + x0};
        GenericDescriptor desc(cfg.backend, voxel_dims(size, cfg.layout), cfg.dtype,
                               to_rpp_layout_3d(cfg.layout));
        std::vector<RpptROI3D> host(n);
        for (Rpp32u i = 0; i < n; ++i) {
            const int w = static_cast<int>(roiW), h = static_cast<int>(cfg.size.h),
                      d = static_cast<int>(cfg.size.d);
            host[i].xyzwhdROI = {{x0, y0, z0}, w, h, d};
            roi[i] = host[i];
            if (cfg.roiType == Roi3D::LTFRBB)
                roi[i].ltfrbbROI = {{x0, y0, z0}, {x0 + w - 1, y0 + h - 1, z0 + d - 1}};
        }
        const std::vector<RpptROI3D> handed(roi.data(), roi.data() + n);

        std::vector<Rpp32f> input(generic_element_count(*desc));
        fill_input_nd<Rpp32f>(input.data(), *desc, cfg.dtype, 0);
        std::vector<Rpp32f> golden = sentinel_buffer<Rpp32f>(input.size());
        std::vector<Rpp32f> other = sentinel_buffer<Rpp32f>(input.size(), 0x5A);
        for (auto* out : {&golden, &other})
            arithmetic_scalar_reference<Rpp32f>(input.data(), out->data(), *desc, handed.data(),
                                                cfg.roiType, ScalarArithmeticOp::FusedMultiplyAdd,
                                                mul.data(), add.data());

        const std::size_t bytes = generic_byte_size(*desc, cfg.dtype);
        DeviceTensor src(cfg.backend, bytes), dst(cfg.backend, bytes);
        std::vector<Rpp32f> actual = sentinel_buffer<Rpp32f>(input.size());
        src.write(input.data(), bytes);
        dst.write(actual.data(), bytes);
        ASSERT_EQ(rppt_fused_multiply_add_scalar(
                      src.ptr(), desc.get(), dst.ptr(), desc.get(), mul.data(), add.data(),
                      roi.data(), to_rpp_roi3d_type(cfg.roiType), handle.get(), cfg.backend),
                  RPP_SUCCESS);
        handle.sync();
        dst.read(actual.data(), bytes);
        ASSERT_TRUE(check_contract(actual, golden, other, Bound{1e-5, 1e-6}));
    }
}

INSTANTIATE_TEST_SUITE_P(Core_Driver, VoxelPointwiseDriverTest,
                         ::testing::ValuesIn(make_voxel_configs(
                             {DType::F32},
                             {VoxelLayout::NCDHW1, VoxelLayout::NCDHW3, VoxelLayout::NDHWC1,
                              VoxelLayout::NDHWC3},
                             {Roi::Full, Roi::Partial}, {Roi3D::XYZWHD, Roi3D::LTFRBB},
                             {{1, 3, 24, 97}, {3, 2, 5, 97}})),
                         voxel_config_param_name);
