// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "rocke/instance_gfx942_attention_dense_builder.h"

#include "attention_dense_internal.hpp"
#include "rocke/error_boundary.hpp"
#include "rocke/helper_helper_rocke.helpers.attention.h"
#include "rocke/helper_rocke.helpers.attention_arch_caps.h"

#include <cstring>

namespace rocke_dense_gfx942
{
const Spec& checked_native_tile(Builder* b, const Spec& spec)
{
    if(spec.base.block_n > max_block_n || spec.base.head_size > max_head_size)
        rocke_i_set_err(b,
                        ROCKE_ERR_VALUE,
                        "gfx942 dense: tile exceeds native builder capacity "
                        "(block_n=%d, max %d; head_size=%d, max %d)",
                        spec.base.block_n,
                        max_block_n,
                        spec.base.head_size,
                        max_head_size);
    return spec;
}

int lds_dma_dwords(Builder* b)
{
    rocke_attn_arch_caps_t caps;
    char err[ROCKE_ERR_MSG_CAP];
    if(!rocke_attn_arch_caps("gfx942", &caps, err, sizeof(err)))
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "%s", err);
    const int dwords = rocke_attn_caps_max_lds_dma_dwords(&caps);
    if(dwords != 1)
        rocke_i_set_err(b,
                        ROCKE_ERR_VALUE,
                        "gfx942 dense attention lane addressing assumes a 1-dword LDS-DMA width; "
                        "the capability table gives %d",
                        dwords);
    return dwords;
}
} // namespace rocke_dense_gfx942

rocke_kernel_def_t* rocke_gfx942_build_attention_dense_new(
    rocke_ir_builder_t* b, const rocke_gfx942_attention_dense_spec_t* spec, const char* arch)
{
    if(b == nullptr)
        return nullptr;
    // Even a refusal or an exception before arena initialization must leave b
    // safe to inspect and free. Never reinterpret an invalid spec as a valid one.
    b->arena = {};
    b->kernel = nullptr;
    return ckc::guard_builder(b, [&]() -> rocke_kernel_def_t* {
        if(arch != nullptr && std::strcmp(arch, "gfx942") != 0)
            rocke_i_set_err(b,
                            ROCKE_ERR_NOTIMPL,
                            "kernels.gfx942.attention_dense is gfx942-only (got %s)",
                            arch);
        char reason[ROCKE_ATTENTION_DENSE_REASON_CAP];
        if(!rocke_gfx942_supports_attention_dense(spec, arch, reason, sizeof(reason)))
            rocke_i_set_err(
                b, ROCKE_ERR_VALUE, "unsupported gfx942 attention_dense spec: %s", reason);
        char name[ROCKE_ATTENTION_DENSE_NAME_CAP];
        const auto status = rocke_gfx942_attention_dense_kernel_name(spec, name, sizeof(name));
        if(status != ROCKE_OK)
            ckc::raise_status(status, "could not encode gfx942 dense kernel name");
        if(rocke_ir_builder_init(b, name) != ROCKE_OK)
            return nullptr;
        rocke_mfma_32x32_c_dist_reset();
        rocke_dense_gfx942::build_single_buffer(b, *spec);
        return rocke_ir_builder_ok(b) ? rocke_ir_builder_kernel(b) : nullptr;
    });
}
