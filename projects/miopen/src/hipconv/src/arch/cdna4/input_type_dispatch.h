#pragma once

#include "types.h"

#include <utility>

namespace hipconv::cdna4
{

// Call `f.template operator()<DT>()` for the data type `type` selects: bf16, tf32 or fp16, where
// any type but bf16 and tf32 is fp16.
//
// A launch and the handles of its kernels share it, so that they pick the same instantiation. With
// `tf32` false a tf32 `type` calls nothing: a config that does not fit tf32 has no such kernel.
template <bool tf32 = true, class F>
void dispatch_input_type(DataType type, F&& f)
{
    if(type == DataType::bf16)
        f.template operator()<DataType::bf16>();
    else if(type == DataType::tf32)
    {
        if constexpr(tf32)
            f.template operator()<DataType::tf32>();
    }
    else
        f.template operator()<DataType::fp16>();
}

// The same for a kernel without a tf32 instantiation: bf16, otherwise fp16.
template <class F>
void dispatch_half_type(DataType type, F&& f)
{
    if(type == DataType::bf16)
        f.template operator()<DataType::bf16>();
    else
        f.template operator()<DataType::fp16>();
}

} // namespace hipconv::cdna4
