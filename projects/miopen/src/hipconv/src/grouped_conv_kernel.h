#pragma once

#include "conv_kernel.h"
#include "launch_params.h"
#include "hipconv/conv_params.hpp"

#include <cstdint>

namespace hipconv
{

// Whether a kernel with group_channels channels per group accepts the layer that par describes.
//
// A kernel that supports 2 channels per group runs each pair of 2-channel groups as one 4-channel
// group with block-diagonal weights.
inline bool grouped_channels_ok(const ConvParams& par, int group_channels, bool two_channels)
{
    if(two_channels && par.channels_per_group() == 2)
        return par.groups % 2 == 0;
    return par.channels_per_group() == group_channels && par.c % group_channels == 0;
}

// The number of 4-channel groups a 4-channel kernel runs: par.groups, or par.groups / 2 at 2
// channels per group.
inline int groups_of_4(const ConvParams& par)
{
    return par.c / 4;
}

// Whether one image of the tensor a grouped fprop or dgrad kernel reads, X or dY, passes 2 GiB.
inline bool grouped_image_past_2gib(const ConvParams& par)
{
    const ConvSize sz(par);
    const size_t bytes =
        par.direction == Direction::Dgrad ? sz.output_grad_bytes() : sz.input_bytes();
    return bytes / par.n > INT32_MAX;
}

// Whether a grouped wgrad kernel's X and dY descriptors, each spanning `planes` planes of its
// tensor, stay below 2 GiB. A plane is one image, or one depth slice of a conv3d. The unsigned
// 32-bit offsets could reach 4 GiB; 2 GiB is the bound grouped_image_past_2gib applies.
inline bool grouped_wgrad_planes_fit(const ConvParams& par, int planes)
{
    if(par.n <= 0)
        return false;
    // wgrad_depth_block indexes the N × D planes of X and N × E of dY in int.
    if(int64_t(par.n) * par.d > INT32_MAX || int64_t(par.n) * par.e > INT32_MAX)
        return false;
    const ConvSize sz(par);
    const size_t x_plane  = sz.input_bytes() / (size_t(par.n) * par.d);
    const size_t dy_plane = sz.output_grad_bytes() / (size_t(par.n) * par.e);
    return x_plane * planes <= INT32_MAX && dy_plane * planes <= INT32_MAX;
}

class GroupedConvKernel : public ConvKernel
{
public:
    using ConvKernel::ConvKernel;

    static constexpr std::string_view FAMILY = "grouped";

    std::string_view name() const override { return FAMILY; }

    hipconv::Algorithm algorithm() const override { return hipconv::Algorithm::Grouped; }

    bool is_applicable(const hipconv::Device& /*dev*/,
                       const hipconv::ConvParams& par) const override
    {
        using namespace hipconv;

        // Supported dtype combinations:
        //   fp16/bf16: input == weight == output (same type)
        //   tf32:      input == weight == tf32, output == fp32
        // Arches without tf32 support narrow this by deriving from an
        // intermediate base that rejects non-fp16 input.
        const bool ok_fp16bf16 =
            (par.input_type == DataType::fp16 || par.input_type == DataType::bf16) &&
            par.weight_type == par.input_type && par.output_type == par.input_type;
        const bool ok_tf32 = par.input_type == DataType::tf32 &&
                             par.weight_type == DataType::tf32 && par.output_type == DataType::fp32;
        if(!ok_fp16bf16 && !ok_tf32)
            return false;
        if(par.order != TensorOrder::NHWC)
            return false;
        if(par.direction != Direction::Fprop && par.direction != Direction::Dgrad)
            return false;
        if(par.kh != 3 || par.kw != 3)
            return false;
        if(par.k != par.c)
            return false;
        if(!group_channels_ok(par))
            return false;
        if((par.stride_h != 1 && par.stride_h != 2) || (par.stride_w != 1 && par.stride_w != 2))
            return false;
        if(par.dilation_h != 1 || par.dilation_w != 1)
            return false;
        if(par.pad_h > par.kh - 1 || par.pad_w > par.kw - 1)
            return false;
        // grouped_image_past_2gib, which every config checks, divides by the batch size.
        if(par.n <= 0)
            return false;
        // Descriptors span an image of X, or of dY in dgrad, or past 2 GiB a row of one, and the
        // weights one descriptor. Row, row-band and plane counts are ints; a dgrad upsample and
        // the bands' rounding take rows past the image's, so rows stop at 2^29.
        const bool fprop     = par.direction == Direction::Fprop;
        const int64_t width  = fprop ? par.w : par.q;
        const int64_t rows   = fprop ? int64_t(par.d) * par.h : int64_t(par.e) * par.p;
        const int64_t planes = int64_t(par.n) * (fprop ? par.e : par.d);
        return width * par.c * sizeof_data_type(par.input_type) <= INT32_MAX &&
               rows <= (int64_t(1) << 29) && planes <= INT32_MAX &&
               ConvSize(par).weight_bytes() <= INT32_MAX;
    }

protected:
    virtual int group_channels() const = 0;
    virtual bool supports_two_channels() const { return false; }

    bool group_channels_ok(const hipconv::ConvParams& par) const
    {
        return grouped_channels_ok(par, group_channels(), supports_two_channels());
    }
};

class GroupedWgradConvKernel : public ConvKernel
{
public:
    using ConvKernel::ConvKernel;

    static constexpr std::string_view FAMILY = "grouped_wgrad";

    std::string_view name() const override { return FAMILY; }

    hipconv::Algorithm algorithm() const override { return hipconv::Algorithm::Grouped; }

    bool is_applicable(const hipconv::Device& /*dev*/,
                       const hipconv::ConvParams& par) const override
    {
        using namespace hipconv;

        // Supported dtype combinations for wgrad:
        //   fp16/bf16: input == delta == dtype, dW == fp32 (or dtype if supports_narrow_dw())
        //   tf32:      input == tf32, delta == fp32, dW == fp32 (delta stores fp32
        //              because tf32 has fp32 storage). Arches without tf32 wgrad
        //              narrow this per-config via is_valid_config.
        const bool ok_fp16bf16 =
            (par.input_type == DataType::fp16 || par.input_type == DataType::bf16) &&
            par.weight_type == par.input_type && par.output_grad_type() == par.input_type;
        const bool ok_tf32 =
            par.input_type == DataType::tf32 && par.output_grad_type() == DataType::fp32;
        if(!ok_fp16bf16 && !ok_tf32)
            return false;
        if(par.direction != Direction::Wgrad)
            return false;
        if(par.order != TensorOrder::NHWC)
            return false;
        // dW is fp32, or for a family that sums in fp32 and rounds once, the input's 16-bit type.
        const bool narrow_dw =
            supports_narrow_dw() && ok_fp16bf16 && par.weight_grad_type == par.input_type;
        if(par.weight_grad_type != DataType::fp32 && !narrow_dw)
            return false;
        if(par.kh != 3 || par.kw != 3)
            return false;
        if(par.k != par.c)
            return false;
        if(!group_channels_ok(par))
            return false;
        const bool stride_ok = (par.stride_h == 1 && par.stride_w == 1) ||
                               (supports_stride2() && par.stride_h == 2 && par.stride_w == 2);
        if(!stride_ok)
            return false;
        if(par.dilation_h != 1 || par.dilation_w != 1)
            return false;
        if(par.pad_h > par.kh - 1 || par.pad_w > par.kw - 1)
            return false;
        return grouped_wgrad_planes_fit(par, 1);
    }

    // Workgroups add dW tiles atomically; a family that reduces them in a fixed order overrides
    // this.
    bool is_deterministic(const hipconv::Device& /*dev*/,
                          const hipconv::ConvParams& /*par*/) const override
    {
        return false;
    }

    // A workgroup walks the whole input height of its images, chaining mfmas_per_row() MFMAs a row
    // into each accumulator, then adds its tile into dW beside the workgroups of every other
    // column block and image. See docs/tolerance.md.
    hipconv::ReductionShape get_reduction_shape(const hipconv::Device& dev,
                                                const hipconv::ConvParams& par) const override
    {
        const int per_row = mfmas_per_row();
        if(per_row == 0)
            return ConvKernel::get_reduction_shape(dev, par);
        const LaunchParams lp = get_launch_params(dev, par);
        const size_t adds =
            static_cast<size_t>(lp.grid.y) * lp.grid.z / static_cast<size_t>(par.kd);
        return {.instruction_k = instruction_k(),
                .chain         = static_cast<size_t>(par.h) * per_row,
                .partials      = static_cast<size_t>(wave_partials() - 1) + adds};
    }

protected:
    // MFMAs one accumulator chains per input row; 0 keeps the default ReductionShape.
    virtual int mfmas_per_row() const { return 0; }
    // Waves whose accumulators the workgroup sums in LDS before its atomics.
    virtual int wave_partials() const { return 1; }
    // Products each MFMA contributes to one accumulator element.
    virtual int instruction_k() const { return 32; }
    virtual bool supports_narrow_dw() const { return false; }
    virtual int group_channels() const = 0;
    virtual bool supports_stride2() const { return false; }
    virtual bool supports_two_channels() const { return false; }

    bool group_channels_ok(const hipconv::ConvParams& par) const
    {
        return grouped_channels_ok(par, group_channels(), supports_two_channels());
    }
};

} // namespace hipconv
