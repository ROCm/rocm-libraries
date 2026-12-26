#pragma once

#include "conv_kernel.h"
#include "hipconv/conv_params.hpp"
#include "types.h"

#include <cmath>

namespace hipconv
{

class DirectConvKernel : public ConvKernel
{
public:
    using ConvKernel::ConvKernel;

    // Default family name; leaves that want a distinct name (e.g. direct_l1)
    // override this.
    static constexpr std::string_view FAMILY = "direct";
    std::string_view name() const override { return FAMILY; }

    hipconv::Algorithm algorithm() const override { return hipconv::Algorithm::Direct; }

    bool is_applicable(const hipconv::Device& /*dev*/,
                       const hipconv::ConvParams& par) const override
    {
        using namespace hipconv;

        if(par.input_type != DataType::fp16 && par.input_type != DataType::bf16)
            return false;
        if(par.weight_type != DataType::fp16 && par.weight_type != DataType::bf16)
            return false;
        if(par.output_type != DataType::fp16 && par.output_type != DataType::bf16)
            return false;
        if(par.input_type != par.weight_type || par.weight_type != par.output_type)
            return false;
        if(par.order != TensorOrder::NHWC)
            return false;
        if(par.direction == Direction::Wgrad)
            return false;
        if(par.stride_h != 1 || par.stride_w != 1)
            return false;
        if(par.dilation_h != 1 || par.dilation_w != 1)
            return false;
        return true;
    }
};

} // namespace hipconv
