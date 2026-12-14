// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "rocke/instance_gfx950_attention_dense_builder.h"

#include "attention_dense_internal.hpp"
#include "rocke/error_boundary.hpp"
#include "rocke/helper_helper_rocke.instances.gfx942.attention_tiled_2d.h"
#include "rocke/helper_rocke.helpers.attention_arch_caps.h"

#include <cstring>

namespace rocke_dense_gfx950
{
const Spec& checked_native_tile(Builder* b, const Spec& spec)
{
    if(spec.base.block_n > max_block_n || spec.base.head_size > max_head_size)
        rocke_i_set_err(b,
                        ROCKE_ERR_VALUE,
                        "gfx950 dense: tile exceeds native builder capacity "
                        "(block_n=%d, max %d; head_size=%d, max %d)",
                        spec.base.block_n,
                        max_block_n,
                        spec.base.head_size,
                        max_head_size);
    return spec;
}

LdsDmaDwords lds_dma_dwords(Builder* b)
{
    rocke_attn_arch_caps_t caps;
    char err[ROCKE_ERR_MSG_CAP];
    if(!rocke_attn_arch_caps("gfx950", &caps, err, sizeof(err)))
        rocke_i_set_err(b, ROCKE_ERR_VALUE, "%s", err);
    // Ascending, so the first entry is the narrowest width.
    const LdsDmaDwords dwords{caps.lds_dma_dwords[0], rocke_attn_caps_max_lds_dma_dwords(&caps)};
    if(dwords.narrow != 1 || dwords.wide != 4)
        rocke_i_set_err(b,
                        ROCKE_ERR_VALUE,
                        "gfx950 dense attention lane addressing assumes LDS-DMA widths (1, 4); "
                        "the capability table gives (%d, %d)",
                        dwords.narrow,
                        dwords.wide);
    return dwords;
}

namespace
{
// The wide layout's slab line holds 8 rows of 64 columns, and the tile's 8 lines
// (block_n 64, the only wide tile) interleave its rows: line l holds rows l, l + 8,
// ... So 8 lanes fill one row of a line, and a line's rows sit 8 apart.
constexpr int wide_dma_line_columns = 64;
constexpr int wide_dma_lines = 8;

// _dma_lane_position: split lane into its row and column bucket of an issue that
// covers several rows.
DmaLanePosition
    dma_lane_position(Builder* b, V lane, int lanes_per_row, int elements_per_lane, int row_step)
{
    V lane_row = DENSE_OP(div, lane, DENSE_OP(const_i32, lanes_per_row));
    V lane_bucket = DENSE_OP(mod, lane, DENSE_OP(const_i32, lanes_per_row));
    return {b, lane_row, lane_bucket, elements_per_lane, row_step};
}
} // namespace

V DmaLanePosition::row() const
{
    if(lane_row == nullptr)
        return static_cast<V>(rocke_i_set_err(
            b,
            ROCKE_ERR_VALUE,
            "DMA lane row failed - rows in the issue=1, expected more than 1 (every lane is "
            "in the issue's first row; add no lane row term)"));
    if(row_step == 1)
        return lane_row;
    return DENSE_OP(mul, lane_row, DENSE_OP(const_i32, row_step));
}

V DmaLanePosition::column() const
{
    return DENSE_OP(mul, lane_bucket, DENSE_OP(const_i32, elements_per_lane));
}

DmaLanePosition narrow_dma_lane_position(Builder* b, V lane, int head_size, int rows_per_instr)
{
    // 2-byte elements, 4 bytes a dword.
    const int elements_per_lane = lds_dma_dwords(b).narrow * 2;
    // One row per issue: the wave's lanes span the row, so the lane is its own
    // column bucket and no op is emitted.
    if(rows_per_instr == 1)
        return {b, nullptr, lane, elements_per_lane, 1};
    return dma_lane_position(b, lane, head_size / elements_per_lane, elements_per_lane, 1);
}

DmaLanePosition wide_dma_lane_position(Builder* b, V lane)
{
    const int elements_per_lane = lds_dma_dwords(b).wide * 2;
    return dma_lane_position(
        b, lane, wide_dma_line_columns / elements_per_lane, elements_per_lane, wide_dma_lines);
}

V rebased_dma_rsrc(Builder* b, V base_ptr, V num_records, V soff_bytes)
{
    V rebased_ptr = rocke_b_global_ptr_offset(b, base_ptr, DENSE_OP(zext, soff_bytes, rocke_i64()));
    // Keep num_records in SGPRs via s_max_i32; select(ult) folds to VALU usub.sat.
    V rem_records = DENSE_OP(smax, DENSE_OP(sub, num_records, soff_bytes), DENSE_OP(const_i32, 0));
    return rocke_b_buffer_rsrc(b, rebased_ptr, rem_records);
}
} // namespace rocke_dense_gfx950

rocke_kernel_def_t* rocke_gfx950_build_attention_dense_new(
    rocke_ir_builder_t* b, const rocke_gfx950_attention_dense_spec_t* spec, const char* arch)
{
    if(b == nullptr)
        return nullptr;
    // Even a refusal or an exception before arena initialization must leave b
    // safe to inspect and free. Never reinterpret an invalid spec as a valid one.
    b->arena = {};
    b->kernel = nullptr;
    return ckc::guard_builder(b, [&]() -> rocke_kernel_def_t* {
        if(arch != nullptr && std::strcmp(arch, "gfx950") != 0)
            rocke_i_set_err(b, ROCKE_ERR_NOTIMPL, "attention_dense is gfx950-only (got %s)", arch);
        char reason[ROCKE_ATTENTION_DENSE_REASON_CAP];
        if(!rocke_gfx950_supports_attention_dense(spec, arch, reason, sizeof(reason)))
            rocke_i_set_err(
                b, ROCKE_ERR_VALUE, "unsupported gfx950 attention_dense spec: %s", reason);
        char name[ROCKE_ATTENTION_DENSE_NAME_CAP];
        const auto status = rocke_gfx950_attention_dense_kernel_name(spec, name, sizeof(name));
        if(status != ROCKE_OK)
            ckc::raise_status(status, "could not encode gfx950 dense kernel name");
        if(rocke_ir_builder_init(b, name) != ROCKE_OK)
            return nullptr;
        rocke_attn2d_c32_dist_reset();
        if(spec->base.persistent)
            rocke_dense_gfx950::build_persistent(b, *spec);
        else
            rocke_dense_gfx950::build_grid(b, *spec);
        return rocke_ir_builder_ok(b) ? rocke_ir_builder_kernel(b) : nullptr;
    });
}
