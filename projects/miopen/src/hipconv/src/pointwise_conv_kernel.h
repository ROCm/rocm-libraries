#pragma once

#include "conv_kernel.h"
#include "explicit_gemm/hipblaslt_matmul.hpp"
#include "hipconv/conv_params.hpp"

#include <algorithm>

namespace hipconv
{

class PointwiseConvKernel : public ConvKernel
{
public:
    using ConvKernel::ConvKernel;

    static constexpr std::string_view FAMILY = "pointwise";

    std::string_view name() const override { return FAMILY; }

    hipconv::Algorithm algorithm() const override { return hipconv::Algorithm::ExplicitGemm; }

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
        if(par.direction == Direction::Wgrad && par.weight_grad_type != DataType::fp32 &&
           !(ok_fp16bf16 && par.weight_grad_type == par.input_type))
            return false;
        // hipBLASLt 1.5.0 has no algorithm for these grouped 16-bit wgrad GEMMs with fp32 dW.
        //
        // Ungrouped layers stay applicable so that kernel selection does not depend on the
        // installed hipBLASLt (registry_test); their launch reports hipErrorNotSupported.
        if(par.groups != 1 && ok_fp16bf16 && par.direction == Direction::Wgrad &&
           par.weight_grad_type == DataType::fp32)
        {
            const int lo = std::min(par.channels_per_group(), par.filters_per_group());
            const int hi = std::max(par.channels_per_group(), par.filters_per_group());
            if(lo == 1 || (lo < 4 && hi < 8))
                return false;
        }
        if(par.order != TensorOrder::NHWC)
            return false;
        if(par.stride_h != 1 || par.stride_w != 1)
            return false;
        if(par.dilation_h != 1 || par.dilation_w != 1)
            return false;
        if(par.pad_h != 0 || par.pad_w != 0)
            return false;
        if(par.p != par.h || par.q != par.w)
            return false;

        return explicit_gemm::gemm_rows_in_int64_range(par);
    }

    size_t get_workspace_size(const hipconv::Device& /*dev*/,
                              const hipconv::ConvParams& par) const override
    {
        return explicit_gemm::gemm_workspace_bytes(par.direction);
    }

    LaunchCost get_launch_cost(const hipconv::Device& dev,
                               const hipconv::ConvParams& par) const override
    {
        LaunchCost cost;
        cost.add(explicit_gemm::gemm_cost(dev, par));
        return cost;
    }
};

} // namespace hipconv
