// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <ostream>
#include <type_traits>
#include <vector>

#include "ck/ck.hpp"
#include "ck/tensor_description/tensor_descriptor.hpp"
#include "ck/utility/math.hpp"
#include "ck/tensor_operation/gpu/device/convolution_backward_data_specialization.hpp"
#include "ck/tensor_operation/gpu/device/tensor_layout.hpp"
#include "ck/tensor_operation/operator_transform/transform_conv_bwd_data_to_gemm_v1.hpp"
#include "ck/tensor_operation/gpu/device/impl/device_grouped_conv_utils.hpp"

using ck::tensor_operation::device::IsBwdDataDimFullyWritten;
using ck::tensor_operation::device::IsBwdDataImageFullyWritten;

namespace {

namespace conv_layout = ck::tensor_layout::convolution;

template <ck::index_t NDim>
using Transform = ck::tensor_operation::TransformConvBwdDataToGemm_v1<
    NDim,
    ck::tensor_operation::device::ConvolutionBackwardDataSpecialization::Default,
    8,
    8,
    128,
    64,
    32,
    true,
    true,
    std::conditional_t<NDim == 2, conv_layout::NHWGK, conv_layout::NDHWGK>,
    std::conditional_t<NDim == 2, conv_layout::GKYXC, conv_layout::GKZYXC>,
    std::conditional_t<NDim == 2, conv_layout::NHWGC, conv_layout::NDHWGC>,
    false,
    ck::half_t,
    ck::half_t,
    1,
    ck::index_t>;

// Conv parameters of one spatial dimension (D, H or W).
struct DimCfg
{
    int input_len;
    int filter_len;
    int stride;
    int dilation;
    int left_pad;
    int right_pad;

    // Output image length (A); 0 if the config has no valid output.
    int OutputLen() const
    {
        const int filter_span = dilation * (filter_len - 1) + 1;
        const int padded_len  = input_len + left_pad + right_pad;
        return padded_len < filter_span ? 0 : (padded_len - filter_span) / stride + 1;
    }

    friend std::ostream& operator<<(std::ostream& os, const DimCfg& c)
    {
        return os << "{input_len=" << c.input_len << " filter_len=" << c.filter_len
                  << " stride=" << c.stride << " dilation=" << c.dilation
                  << " left_pad=" << c.left_pad << " right_pad=" << c.right_pad << "}";
    }
};

// Pixels the real transform can write, indexed in row-major order over the spatial dims. For
// every GEMM the op would launch (one per tile-index combination), take the transform's C
// descriptor (GEMM (m, n) -> input pixel offset) and enumerate all (m, n=0) that map to a valid
// in-image offset. Lower-dimensional cases are expressed with trivial (1-pixel) dims.
template <ck::index_t NDim>
std::vector<bool> GemmWrittenPixels(const std::array<DimCfg, NDim>& cfg)
{
    using ArrLen = std::array<ck::index_t, NDim + 3>;
    using ArrDim = std::array<ck::index_t, NDim>;

    // layout [G, N, K/C, spatial...]; G = N = K = C = 1. Spatial strides are row-major, so the
    // input pixel offset is the row-major linear index.
    ArrLen a_len{1, 1, 1}, a_str{}, b_len{1, 1, 1}, b_str{}, e_len{1, 1, 1}, e_str{};
    ArrDim strides{}, dilations{}, lpads{}, rpads{};
    int a_total = 1, b_total = 1, e_total = 1;
    for(int i = 0; i < NDim; ++i)
    {
        a_len[3 + i] = cfg[i].OutputLen();
        b_len[3 + i] = cfg[i].filter_len;
        e_len[3 + i] = cfg[i].input_len;
        a_total *= cfg[i].OutputLen();
        b_total *= cfg[i].filter_len;
        e_total *= cfg[i].input_len;
        strides[i]   = cfg[i].stride;
        dilations[i] = cfg[i].dilation;
        lpads[i]     = cfg[i].left_pad;
        rpads[i]     = cfg[i].right_pad;
    }
    a_str[0] = a_str[1] = a_total;
    b_str[0] = b_str[1] = b_total;
    e_str[0] = e_str[1] = e_total;
    a_str[2] = b_str[2] = e_str[2] = 1;
    int a_run = 1, b_run = 1, e_run = 1;
    for(int i = NDim - 1; i >= 0; --i)
    {
        a_str[3 + i] = a_run;
        b_str[3 + i] = b_run;
        e_str[3 + i] = e_run;
        a_run *= cfg[i].OutputLen();
        b_run *= cfg[i].filter_len;
        e_run *= cfg[i].input_len;
    }

    ArrDim num_tilde{};
    int num_gemms = 1;
    for(int i = 0; i < NDim; ++i)
    {
        num_tilde[i] = cfg[i].stride / ck::math::gcd(cfg[i].stride, cfg[i].dilation);
        num_gemms *= num_tilde[i];
    }

    std::vector<bool> written(e_total, false);
    for(int gemm = 0; gemm < num_gemms; ++gemm)
    {
        // decode the tile index of every dim (the op loops z, y, x tilde nested)
        ArrDim tildes{};
        int rest       = gemm;
        int dot_slices = 1;
        for(int i = NDim - 1; i >= 0; --i)
        {
            tildes[i] = rest % num_tilde[i];
            rest /= num_tilde[i];
            dot_slices *=
                ck::math::integer_divide_ceil(cfg[i].filter_len - tildes[i], num_tilde[i]);
        }
        // same skip rule as the op's Argument constructor
        if(dot_slices <= 0)
        {
            continue;
        }

        const Transform<NDim> transform{
            a_len, a_str, b_len, b_str, e_len, e_str, strides, dilations, lpads, rpads, tildes, 1};

        const auto c_desc = transform.MakeCDescriptor_M_N();
        const int gemm_m  = c_desc.GetLength(ck::Number<0>{});
        for(int m = 0; m < gemm_m; ++m)
        {
            const auto coord = ck::make_tensor_coordinate(c_desc, ck::make_multi_index(m, 0));
            if(!ck::coordinate_has_valid_offset(c_desc, coord))
            {
                continue; // padding region, not written
            }
            const int offset = coord.GetOffset();
            EXPECT_GE(offset, 0);
            EXPECT_LT(offset, e_total);
            if(offset >= 0 && offset < e_total)
            {
                written[offset] = true;
            }
        }
    }
    return written;
}

bool AllWritten(const std::vector<bool>& v)
{
    return std::all_of(v.begin(), v.end(), [](bool b) { return b; });
}

// All valid single-dim configs in the given ranges.
std::vector<DimCfg> MakeCfgs(int max_input_len,
                             int max_filter_len,
                             int max_stride,
                             int max_dilation,
                             int max_left_pad,
                             int max_right_pad)
{
    std::vector<DimCfg> cfgs;
    for(int input_len = 1; input_len <= max_input_len; ++input_len)
        for(int filter_len = 1; filter_len <= max_filter_len; ++filter_len)
            for(int stride = 1; stride <= max_stride; ++stride)
                for(int dilation = 1; dilation <= max_dilation; ++dilation)
                    for(int left_pad = 0; left_pad <= max_left_pad; ++left_pad)
                        for(int right_pad = 0; right_pad <= max_right_pad; ++right_pad)
                        {
                            const DimCfg cfg{
                                input_len, filter_len, stride, dilation, left_pad, right_pad};
                            if(cfg.OutputLen() > 0)
                            {
                                cfgs.push_back(cfg);
                            }
                        }
    return cfgs;
}

bool DimWritten(const DimCfg& c)
{
    return IsBwdDataDimFullyWritten(c.input_len, c.filter_len, c.stride, c.dilation, c.left_pad);
}

// Calls IsBwdDataImageFullyWritten with the arrays the op passes: lengths in [G, N, K/C,
// spatial...] layout (G = N = K = C = 1 here) and per-dim strides, dilations and left pads.
template <int NDim>
bool ImageWritten(const std::array<DimCfg, NDim>& cfg)
{
    std::array<int, NDim + 3> filter_lens{1, 1, 1}, input_lens{1, 1, 1};
    std::array<int, NDim> strides{}, dilations{}, left_pads{};
    for(int i = 0; i < NDim; ++i)
    {
        filter_lens[3 + i] = cfg[i].filter_len;
        input_lens[3 + i]  = cfg[i].input_len;
        strides[i]         = cfg[i].stride;
        dilations[i]       = cfg[i].dilation;
        left_pads[i]       = cfg[i].left_pad;
    }
    return IsBwdDataImageFullyWritten<NDim>(filter_lens, input_lens, strides, dilations, left_pads);
}

} // namespace

// Checks IsBwdDataDimFullyWritten (one spatial dim) against the real bwd data transform.
// Sweeps ~34k combinations of input length, filter, stride, dilation and left/right pad. For each,
// the reference (GemmWrittenPixels) builds the transform for every GEMM the op would launch and
// enumerates the input pixels its C descriptor can write. The predicate must return true if that
// set is the whole dim, and false if at least one pixel is missing from it. H is a trivial 1-pixel
// dim, so only W is under test. This is the main test: it is what pins the predicate to the
// kernel's actual write pattern.
TEST(BwdDataImageWritten, Dim1DExhaustive)
{
    const DimCfg trivial{1, 1, 1, 1, 0, 0};
    int num_cases = 0, num_gaps = 0;
    for(const auto& cfg : MakeCfgs(24, 6, 5, 3, 3, 3))
    {
        const bool expected = AllWritten(GemmWrittenPixels<2>(std::array<DimCfg, 2>{trivial, cfg}));
        const bool actual   = DimWritten(cfg);
        ASSERT_EQ(actual, expected) << cfg;
        ++num_cases;
        num_gaps += !expected;
    }
    EXPECT_GT(num_gaps, 0);
    EXPECT_GT(num_cases - num_gaps, 0);
}

// Checks IsBwdDataImageFullyWritten (all spatial dims) against the real bwd data transform.
// Takes ~400 valid per-dim configs and tests every (H, W) pair. The reference enumerates the 2D
// pixels the transform can write. The predicate must return true if every pixel is written, and
// false if at least one pixel is not written. Because both dims vary at once, this verifies that
// dims combine as "a gap in any dim means the image has a gap", including pairs where exactly one
// dim has a gap on its own.
TEST(BwdDataImageWritten, Dim2DPairs)
{
    const auto cfgs = MakeCfgs(6, 3, 3, 2, 2, 1);

    int num_cases = 0, num_gaps = 0, num_mixed = 0;
    for(const auto& H : cfgs)
    {
        for(const auto& W : cfgs)
        {
            const std::array<DimCfg, 2> cfg{H, W};
            const bool expected = AllWritten(GemmWrittenPixels<2>(cfg));
            const bool actual   = ImageWritten<2>(cfg);
            ASSERT_EQ(actual, expected) << "H" << H << " W" << W;
            ++num_cases;
            num_gaps += !expected;
            // exactly one dim has a gap on its own
            num_mixed += DimWritten(H) != DimWritten(W);
        }
    }
    EXPECT_GT(num_gaps, 0);
    EXPECT_GT(num_cases - num_gaps, 0);
    EXPECT_GT(num_mixed, 0);
}

// Same as Dim2DPairs for 3D (D, H, W), which goes through the 3D transform (ZTilde > 1 etc.).
// All triples of a deterministic subsample of the per-dim configs are tested, so the sweep stays
// small while still containing triples with 0, 1, 2 and 3 dims having a gap on their own.
TEST(BwdDataImageWritten, Dim3DTriples)
{
    const auto all = MakeCfgs(4, 3, 3, 2, 1, 1);
    std::vector<DimCfg> cfgs;
    for(std::size_t i = 0; i < all.size(); i += 5)
    {
        cfgs.push_back(all[i]);
    }

    int num_cases = 0, num_gaps = 0;
    std::array<int, 4> num_dims_with_gap{};
    for(const auto& D : cfgs)
    {
        for(const auto& H : cfgs)
        {
            for(const auto& W : cfgs)
            {
                const std::array<DimCfg, 3> cfg{D, H, W};
                const bool expected = AllWritten(GemmWrittenPixels<3>(cfg));
                const bool actual   = ImageWritten<3>(cfg);
                ASSERT_EQ(actual, expected) << "D" << D << " H" << H << " W" << W;
                ++num_cases;
                num_gaps += !expected;
                ++num_dims_with_gap[!DimWritten(D) + !DimWritten(H) + !DimWritten(W)];
            }
        }
    }
    EXPECT_GT(num_gaps, 0);
    EXPECT_GT(num_cases - num_gaps, 0);
    for(int k = 0; k <= 3; ++k)
    {
        EXPECT_GT(num_dims_with_gap[k], 0) << "no triple with " << k << " gapped dims";
    }
}
