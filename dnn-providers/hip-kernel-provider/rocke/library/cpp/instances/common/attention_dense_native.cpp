// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "attention_dense_common.hpp"

#include "rocke/helper_rocke.helpers.attention_arch_caps.h"
#include "rocke/ir_internal.h"

namespace rocke_dense_common
{
void check_native_tile(Builder* b, const char* arch, const rocke_attention_dense_spec_t& base)
{
    if(base.block_n > max_block_n || base.head_size > max_head_size)
        rocke_i_set_err(b,
                        ROCKE_ERR_VALUE,
                        "%s dense: tile exceeds native builder capacity "
                        "(block_n=%d, max %d; head_size=%d, max %d)",
                        arch,
                        base.block_n,
                        max_block_n,
                        base.head_size,
                        max_head_size);
}

LdsDmaDwords lds_dma_dwords(Builder* b, const char* arch)
{
    rocke_attn_arch_caps_t caps;
    char err[ROCKE_ERR_MSG_CAP];
    if(!rocke_attn_arch_caps(arch, &caps, err, sizeof(err)))
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "%s", err);
    // Ascending, so the first entry is the narrowest width.
    return {caps.lds_dma_dwords[0], rocke_attn_caps_max_lds_dma_dwords(&caps)};
}
} // namespace rocke_dense_common
