#pragma once

#include "conv_kernel.h"
#include "hipconv/conv_params.hpp"

namespace hipconv
{

// Shared base for the depthwise convolution kernel family.
//
// Only checks the data invariants every depthwise kernel requires: a supported dtype
// combination and NHWC layout. The depthwise-shape gate (groups == C == K) lives in the
// backend's is_applicable; everything else is checked by the concrete kernel that overrides
// this -- including whether it implements tf32, which the CDNA4 and CDNA5 1D Toeplitz ones and
// the CDNA4 Hankel wgrad one do.
class DepthwiseConvKernel : public ConvKernel
{
public:
    using ConvKernel::ConvKernel;

    static constexpr std::string_view FAMILY = "depthwise";

    std::string_view name() const override { return FAMILY; }

    hipconv::Algorithm algorithm() const override { return hipconv::Algorithm::Depthwise; }

    bool is_applicable(const hipconv::Device& /*dev*/,
                       const hipconv::ConvParams& par) const override
    {
        using namespace hipconv;
        const bool ok_fp16bf16 =
            (par.input_type == DataType::fp16 || par.input_type == DataType::bf16) &&
            par.weight_type == par.input_type && par.output_type == par.input_type;
        const bool ok_tf32 = par.input_type == DataType::tf32 &&
                             par.weight_type == DataType::tf32 && par.output_type == DataType::fp32;
        if(!ok_fp16bf16 && !ok_tf32)
            return false;
        if(par.order != TensorOrder::NHWC)
            return false;
        return true;
    }
};

// Shared base for depthwise weights-gradient kernels. The two contraction
// operands remain fp16/bf16 and dW is accumulated in fp32; dW is returned as fp32
// or in the operands' type.
class DepthwiseWgradConvKernel : public ConvKernel
{
public:
    using ConvKernel::ConvKernel;

    static constexpr std::string_view FAMILY = "depthwise_wgrad_hankel";

    std::string_view name() const override { return FAMILY; }

    hipconv::Algorithm algorithm() const override { return hipconv::Algorithm::Depthwise; }

    bool is_applicable(const hipconv::Device& /*dev*/,
                       const hipconv::ConvParams& par) const override
    {
        using namespace hipconv;
        if(par.direction != Direction::Wgrad)
            return false;
        if(par.input_type != DataType::fp16 && par.input_type != DataType::bf16)
            return false;
        if(par.output_grad_type() != par.input_type)
            return false;
        if(par.weight_grad_type != DataType::fp32 && par.weight_grad_type != par.input_type)
            return false;
        if(par.order != TensorOrder::NHWC)
            return false;
        if(par.stride_h != par.stride_w || (par.stride_h != 1 && par.stride_h != 2))
            return false;
        if(par.dilation_h != 1 || par.dilation_w != 1)
            return false;
        if(par.pad_h > par.kh - 1 || par.pad_w > par.kw - 1)
            return false;
        return true;
    }
};

} // namespace hipconv
