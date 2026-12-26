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

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "framework/backend_memory.hpp"
#include "framework/compare.hpp"
#include "framework/config_param.hpp"
#include "framework/skip_list.hpp"
#include "framework/tensor_setup.hpp"
#include "framework/voxel_config_param.hpp"
#include "reference/gaussian_noise_voxel_ref.hpp"

using namespace rpptest;

namespace {

// Correctness only covers mean 0 / stdDev 0, where the noise is a seed-independent passthrough; the
// kernel's RNG stream is not specified by the API, so no golden exists elsewhere. Negative covers
// the documented parameter contract.
constexpr Rpp32u kSeed = 42u;

template <typename T>
void run_gaussian_noise_voxel(const VoxelConfig& cfg) {
    GenericDescriptor desc(cfg.backend, voxel_dims(cfg.size, cfg.layout), cfg.dtype,
                           to_rpp_layout_3d(cfg.layout));
    const std::size_t count = generic_element_count(*desc);
    const std::size_t bytes = generic_byte_size(*desc, cfg.dtype);

    std::vector<T> input(count);
    fill_input_nd<T>(input.data(), *desc, cfg.dtype, 0);

    PinnedArray<Rpp32f> mean(cfg.backend, cfg.size.n), stdDev(cfg.backend, cfg.size.n);
    for (Rpp32u i = 0; i < cfg.size.n; ++i) {
        mean[i] = 0.0f;  // the RNG-free identity corner
        stdDev[i] = 0.0f;
    }

    // The golden and the comparator read roiHost, never the pinned copy: the HIP op rewrites the
    // caller's ROI tensor in place.
    const std::vector<RpptROI3D> roiHost = make_voxel_roi(cfg.size, cfg.roi, cfg.roiType);
    PinnedArray<RpptROI3D> roi(cfg.backend, cfg.size.n);
    for (Rpp32u i = 0; i < cfg.size.n; ++i) roi[i] = roiHost[i];

    // Both sides start at the sentinel so a voxel the op never writes cannot pass as zero.
    std::vector<T> golden(count, nd_slack_poison<T>(cfg.dtype));
    std::vector<T> actual = golden;
    gaussian_noise_voxel_identity_reference<T>(input.data(), golden.data(), *desc, roiHost.data(),
                                               cfg.roiType);

    DeviceTensor src(cfg.backend, bytes), dst(cfg.backend, bytes);
    src.write(input.data(), bytes);
    dst.write(actual.data(), bytes);

    RppHandle handle(cfg.backend, cfg.size.n);
    ASSERT_EQ(rppt_gaussian_noise_voxel(src.ptr(), desc.get(), dst.ptr(), desc.get(), mean.data(),
                                        stdDev.data(), kSeed, roi.data(),
                                        to_rpp_roi3d_type(cfg.roiType), handle.get(), cfg.backend),
              RPP_SUCCESS);

    handle.sync();  // drain the op's stream before copying results back
    dst.read(actual.data(), bytes);

    // Bit-exact: the (0, 0) corner adds literal zero.
    EXPECT_TRUE(compare_voxel_roi<T>(actual.data(), golden.data(), *desc, roiHost.data(),
                                     cfg.roiType, 0.0));
}

// One out-of-contract parameter pair per case; the header requires meanTensor[i] >= 0 and
// stdDevTensor[i] >= 0.
struct GaussianNoiseVoxelNegativeParams {
    float mean;
    float stdDev;
    std::string name() const {
        return "m" + num_token(mean) + "_s" + num_token(stdDev);
    }
};

// Only the status is asserted: the header does not name which RPP_ERROR* applies.
template <typename T>
void run_gaussian_noise_voxel_negative(const VoxelConfig& cfg,
                                       const GaussianNoiseVoxelNegativeParams& op) {
    GenericDescriptor desc(cfg.backend, voxel_dims(cfg.size, cfg.layout), cfg.dtype,
                           to_rpp_layout_3d(cfg.layout));
    const std::size_t count = generic_element_count(*desc);
    const std::size_t bytes = generic_byte_size(*desc, cfg.dtype);

    std::vector<T> input(count);
    fill_input_nd<T>(input.data(), *desc, cfg.dtype, 0);

    PinnedArray<Rpp32f> mean(cfg.backend, cfg.size.n), stdDev(cfg.backend, cfg.size.n);
    for (Rpp32u i = 0; i < cfg.size.n; ++i) {
        mean[i] = op.mean;
        stdDev[i] = op.stdDev;
    }

    const std::vector<RpptROI3D> roiHost = make_voxel_roi(cfg.size, cfg.roi, cfg.roiType);
    PinnedArray<RpptROI3D> roi(cfg.backend, cfg.size.n);
    for (Rpp32u i = 0; i < cfg.size.n; ++i) roi[i] = roiHost[i];

    DeviceTensor src(cfg.backend, bytes), dst(cfg.backend, bytes);
    src.write(input.data(), bytes);
    dst.write(input.data(), bytes);

    RppHandle handle(cfg.backend, cfg.size.n);
    const RppStatus status = rppt_gaussian_noise_voxel(
        src.ptr(), desc.get(), dst.ptr(), desc.get(), mean.data(), stdDev.data(), kSeed, roi.data(),
        to_rpp_roi3d_type(cfg.roiType), handle.get(), cfg.backend);
    handle.sync();
    EXPECT_NE(status, RPP_SUCCESS)
        << "gaussian_noise_voxel accepted out-of-contract parameters (mean " << op.mean
        << ", stdDev " << op.stdDev << ")";
}

// Distribution of the noise itself: a zero input makes dst the noise, N(mean, stdDev). The RNG
// stream is not specified, so only the statistics are checked, against what the request implies.
struct GaussianNoiseVoxelStatsParams {
    float mean;
    float stdDev;
    std::string name() const {
        return "m" + num_token(mean) + "_s" + num_token(stdDev);
    }
};

void run_gaussian_noise_voxel_stats(const VoxelConfig& cfg,
                                    const GaussianNoiseVoxelStatsParams& op) {
    GenericDescriptor desc(cfg.backend, voxel_dims(cfg.size, cfg.layout), cfg.dtype,
                           to_rpp_layout_3d(cfg.layout));
    const std::size_t count = generic_element_count(*desc);
    const std::size_t bytes = generic_byte_size(*desc, cfg.dtype);

    std::vector<Rpp32f> input(count, 0.0f), actual(count, nd_slack_poison<Rpp32f>(cfg.dtype));

    PinnedArray<Rpp32f> mean(cfg.backend, cfg.size.n), stdDev(cfg.backend, cfg.size.n);
    for (Rpp32u i = 0; i < cfg.size.n; ++i) {
        mean[i] = op.mean;
        stdDev[i] = op.stdDev;
    }
    const std::vector<RpptROI3D> roiHost = make_voxel_roi(cfg.size, cfg.roi, cfg.roiType);
    PinnedArray<RpptROI3D> roi(cfg.backend, cfg.size.n);
    for (Rpp32u i = 0; i < cfg.size.n; ++i) roi[i] = roiHost[i];

    DeviceTensor src(cfg.backend, bytes), dst(cfg.backend, bytes);
    src.write(input.data(), bytes);
    dst.write(actual.data(), bytes);

    RppHandle handle(cfg.backend, cfg.size.n);
    ASSERT_EQ(rppt_gaussian_noise_voxel(src.ptr(), desc.get(), dst.ptr(), desc.get(), mean.data(),
                                        stdDev.data(), kSeed, roi.data(),
                                        to_rpp_roi3d_type(cfg.roiType), handle.get(), cfg.backend),
              RPP_SUCCESS);
    handle.sync();
    dst.read(actual.data(), bytes);

    // The ROI is the whole dense tensor.
    double sum = 0, sumSq = 0;
    std::size_t beyond1 = 0, beyond2 = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const double z = (actual[i] - op.mean) / op.stdDev;
        sum += z;
        sumSq += z * z;
        beyond1 += std::fabs(z) > 1.0;
        beyond2 += std::fabs(z) > 2.0;
    }
    const double n = static_cast<double>(count);
    // Normal: 31.7% beyond 1 stddev, 4.55% beyond 2. Bounds are about 4 standard errors wide at the
    // smallest effective sample count.
    EXPECT_NEAR(sum / n, 0.0, 0.1) << "mean off the requested mean";
    EXPECT_NEAR(std::sqrt(sumSq / n), 1.0, 0.05) << "stddev off the requested stddev";
    EXPECT_NEAR(beyond1 / n, 0.317, 0.035) << "share beyond 1 stddev";
    EXPECT_NEAR(beyond2 / n, 0.0455, 0.012) << "share beyond 2 stddev";
}

}  // namespace

// Full name:
// Voxel_Effects/GaussianNoiseVoxelTest.Correctness/<Backend>_<DType>to<DType>_<Layout>_<Roi>_<Roi3DType>_<Shape>
class GaussianNoiseVoxelTest : public SkipListTest<VoxelConfig> {};

TEST_P(GaussianNoiseVoxelTest, Correctness) {
    const VoxelConfig& cfg = GetParam();
    if (cfg.dtype == DType::U8)
        run_gaussian_noise_voxel<Rpp8u>(cfg);
    else
        run_gaussian_noise_voxel<Rpp32f>(cfg);
}

// u8 -> u8 and f32 -> f32 are the op's only documented conversions.
INSTANTIATE_TEST_SUITE_P(Voxel_Effects, GaussianNoiseVoxelTest,
                         ::testing::ValuesIn(make_voxel_configs(
                             {DType::U8, DType::F32},
                             {VoxelLayout::NCDHW1, VoxelLayout::NCDHW3, VoxelLayout::NDHWC3},
                             {Roi::Full, Roi::Partial}, {Roi3D::XYZWHD, Roi3D::LTFRBB},
                             {presets::kDefaultVolume, presets::kTailVolume})),
                         voxel_config_param_name);

// Full name:
// Voxel_Effects/GaussianNoiseVoxelNegativeTest.Negative/<Backend>_..._m<M>_s<S>
class GaussianNoiseVoxelNegativeTest
    : public SkipListTest<VoxelWithParams<GaussianNoiseVoxelNegativeParams>> {};

TEST_P(GaussianNoiseVoxelNegativeTest, Negative) {
    const auto& p = GetParam();
    run_gaussian_noise_voxel_negative<Rpp32f>(p.cfg, p.op);
}

INSTANTIATE_TEST_SUITE_P(Voxel_Effects, GaussianNoiseVoxelNegativeTest,
                         ::testing::ValuesIn(voxel_with_params<GaussianNoiseVoxelNegativeParams>(
                             make_voxel_configs({DType::F32}, {VoxelLayout::NCDHW1}, {Roi::Full},
                                                {Roi3D::XYZWHD}),
                             {GaussianNoiseVoxelNegativeParams{-0.5f, 1.0f},
                              GaussianNoiseVoxelNegativeParams{0.5f, -1.0f}})),
                         voxel_op_config_name<GaussianNoiseVoxelNegativeParams>);

// Full name:
// Voxel_Effects/GaussianNoiseVoxelStatsTest.Statistics/<Backend>_..._m<M>_s<S>
class GaussianNoiseVoxelStatsTest
    : public SkipListTest<VoxelWithParams<GaussianNoiseVoxelStatsParams>> {};

TEST_P(GaussianNoiseVoxelStatsTest, Statistics) {
    const auto& p = GetParam();
    run_gaussian_noise_voxel_stats(p.cfg, p.op);
}

namespace {

// HOST leaves part of a 3-channel volume without noise in both layouts, so only HIP covers those.
std::vector<VoxelConfig> gaussian_noise_voxel_stats_configs() {
    std::vector<VoxelConfig> configs = make_voxel_configs(
        {DType::F32}, {VoxelLayout::NCDHW1, VoxelLayout::NCDHW3, VoxelLayout::NDHWC3}, {Roi::Full},
        {Roi3D::XYZWHD}, {{2, 16, 64, 64}});
    configs.erase(std::remove_if(configs.begin(), configs.end(),
                                 [](const VoxelConfig& c) {
                                     return c.backend == RPP_HOST_BACKEND &&
                                            c.layout != VoxelLayout::NCDHW1;
                                 }),
                  configs.end());
    return configs;
}

}  // namespace

INSTANTIATE_TEST_SUITE_P(Voxel_Effects, GaussianNoiseVoxelStatsTest,
                         ::testing::ValuesIn(voxel_with_params<GaussianNoiseVoxelStatsParams>(
                             gaussian_noise_voxel_stats_configs(),
                             {GaussianNoiseVoxelStatsParams{0.0f, 0.5f},
                              GaussianNoiseVoxelStatsParams{0.0f, 2.0f},
                              GaussianNoiseVoxelStatsParams{1.0f, 2.0f}})),
                         voxel_op_config_name<GaussianNoiseVoxelStatsParams>);
