#pragma once

#include "conv_kernel.h"
#include "hipconv/conv_params.hpp"

namespace hipconv
{

// Shared base for the stream family: kernels that hold a layer's weights in registers and stream
// the activations through them (docs/algorithms/stream/stream-pointwise.md).
class StreamConvKernel : public ConvKernel
{
public:
    using ConvKernel::ConvKernel;

    static constexpr std::string_view FAMILY = "stream";

    std::string_view name() const override { return FAMILY; }

    hipconv::Algorithm algorithm() const override { return hipconv::Algorithm::Stream; }

    bool is_applicable(const hipconv::Device& /*dev*/,
                       const hipconv::ConvParams& par) const override
    {
        using namespace hipconv;
        if(par.input_type != DataType::fp16 && par.input_type != DataType::bf16)
            return false;
        if(par.weight_type != par.input_type || par.output_type != par.input_type)
            return false;
        return par.order == TensorOrder::NHWC;
    }
};

} // namespace hipconv
