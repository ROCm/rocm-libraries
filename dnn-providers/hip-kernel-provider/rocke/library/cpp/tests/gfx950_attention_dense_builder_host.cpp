// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "../instances/gfx950/attention_dense_internal.hpp"
#include "rocke/error_boundary.hpp"
#include "rocke/instance_gfx950_attention_dense_builder.h"
#include "rocke/ir_serialize.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <latch>
#include <memory>
#include <string>
#include <string_view>
#include <thread>

namespace
{
using Spec = rocke_gfx950_attention_dense_spec_t;
using Text = std::unique_ptr<char, decltype(&std::free)>;

bool check_refusal(rocke_ir_builder_t& b,
                   rocke_kernel_def_t* kernel,
                   rocke_status_t status,
                   const char* prefix)
{
    const auto actual = rocke_ir_builder_status(&b);
    const char* error = rocke_ir_builder_error(&b);
    const bool ok
        = !kernel && actual == status && error && std::string_view(error).starts_with(prefix);
    if(!ok)
        std::fprintf(stderr,
                     "expected refusal %d '%s...', got kernel=%p status=%d '%s'\n",
                     int(status),
                     prefix,
                     static_cast<void*>(kernel),
                     int(actual),
                     error ? error : "");
    rocke_ir_builder_free(&b);
    return ok;
}

bool refused(rocke_ir_builder_t& b,
             const Spec* spec,
             const char* arch,
             rocke_status_t status,
             const char* prefix)
{
    return check_refusal(b, rocke_gfx950_build_attention_dense_new(&b, spec, arch), status, prefix);
}

// Public spec admission already rejects these tiles. Enter each native body
// directly, under the same error boundary, to test its own storage limit.
bool capacity_refused(rocke_ir_builder_t& b, const Spec& spec)
{
    auto* kernel = ckc::guard_builder(&b, [&]() -> rocke_kernel_def_t* {
        if(rocke_ir_builder_init(&b, "tile_capacity") != ROCKE_OK)
            return nullptr;
        if(spec.base.persistent)
            rocke_dense_gfx950::build_persistent(&b, spec);
        else
            rocke_dense_gfx950::build_grid(&b, spec);
        return rocke_ir_builder_kernel(&b);
    });
    return check_refusal(
        b, kernel, ROCKE_ERR_VALUE, "gfx950 dense: tile exceeds native builder capacity");
}

// At head size 128 one narrow K/V DMA issue covers one row, so every lane is in
// it: asking for the lane's row refuses, with the Python engine's message.
bool one_row_issue_has_no_lane_row(rocke_ir_builder_t& b)
{
    auto* kernel = ckc::guard_builder(&b, [&]() -> rocke_kernel_def_t* {
        if(rocke_ir_builder_init(&b, "one_row_issue") != ROCKE_OK)
            return nullptr;
        rocke_dense_gfx950::narrow_dma_lane_position(&b, rocke_b_lane_id(&b), 128, 1).row();
        return rocke_ir_builder_ok(&b) ? rocke_ir_builder_kernel(&b) : nullptr;
    });
    return check_refusal(
        b,
        kernel,
        ROCKE_ERR_VALUE,
        "DMA lane row failed - rows in the issue=1, expected more than 1 (every lane is in "
        "the issue's first row; add no lane row term)");
}

// Preserve the serializer's own bytes independently of the arena.
Text snapshot(rocke_ir_builder_t& b, rocke_kernel_def_t* kernel, const char* label)
{
    char* text = nullptr;
    if(!kernel || rocke_ir_builder_status(&b) != ROCKE_OK || rocke_ir_builder_kernel(&b) != kernel)
        std::fprintf(stderr, "%s: build failed: %s\n", label, rocke_ir_builder_error(&b));
    else if(rocke_ir_serialize(kernel, &text) != ROCKE_OK || !text)
        std::fprintf(stderr, "%s: could not serialize returned kernel\n", label);
    return Text(text, &std::free);
}

bool scheduled_as(std::string_view ir, bool persistent)
{
    // Both variants do real attention math. Only the ordinary grid decodes
    // multiple block-id axes; persistent CTAs stride over work items from x.
    constexpr std::string_view id = "gpu.block_id";
    const auto first = ir.find(id);
    return ir.find("mfma_f32_32x32x16_bf16") != ir.npos && first != ir.npos
           && (ir.find(id, first + id.size()) == ir.npos) == persistent;
}
// The keep test reads the threshold; the mask tile loads from the mask row.
bool applies_dropout(std::string_view ir, bool mask)
{
    if(!mask)
        return ir.find("%dropout_threshold ) { pred") != ir.npos;
    const auto row = ir.find(" = tile.global_ptr_add ( %dropout_mask,");
    if(row == ir.npos)
        return false;
    const auto name = ir.rfind('%', row);
    const std::string load
        = "global_load_vN ( " + std::string(ir.substr(name, ir.find(' ', name) - name)) + ",";
    return ir.find(load, row) != ir.npos;
}
} // namespace

int main()
{
    Spec grid = rocke_gfx950_attention_dense_spec_default();
    grid.base.batch = 1;
    grid.base.num_query_heads = 4;
    grid.base.num_kv_heads = 2;
    grid.base.seqlen_q = grid.base.seqlen_kv = 256;
    grid.base.head_size = 64;
    grid.base.block_m = 256;
    grid.base.block_n = 256; // Fills the scores and P packs.
    grid.base.dtype = "bf16";
    grid.base.causal = false;
    Spec persistent = grid;
    persistent.base.head_size = 128; // Fills the output accumulators and Q packs.
    persistent.base.block_n = 64;
    persistent.base.persistent = true;
    persistent.base.num_persistent = 2;

    // The entry point initializes fresh storage, even when rejecting before
    // arena allocation. The caller frees after *each* call before reusing b.
    rocke_ir_builder_t b;
    Spec invalid = grid;
    invalid.base.head_size = 63;
    if(!refused(
           b, &invalid, "gfx942", ROCKE_ERR_NOTIMPL, "attention_dense is gfx950-only (got gfx942)")
       || !refused(
           b,
           &invalid,
           "gfx950",
           ROCKE_ERR_VALUE,
           "unsupported gfx950 attention_dense spec: invalid Gfx950AttentionDenseSpec: head_size")
       || !refused(b,
                   nullptr,
                   nullptr,
                   ROCKE_ERR_VALUE,
                   "unsupported gfx950 attention_dense spec: attention dense spec is NULL"))
        return 1;
    Spec unsupported = grid;
    unsupported.kv_segments = 0; // Constructible, rejected by the support gate.
    if(!refused(b,
                &unsupported,
                nullptr,
                ROCKE_ERR_VALUE,
                "unsupported gfx950 attention_dense spec: kv_segments"))
        return 1;
    Spec dropout = grid;
    dropout.dropout = true;
    Spec dropout_mask = persistent;
    dropout_mask.dropout_mask = true;
    Spec split_dropout = dropout;
    split_dropout.kv_segments = 2;
    if(!refused(b,
                &split_dropout,
                nullptr,
                ROCKE_ERR_VALUE,
                "unsupported gfx950 attention_dense spec: invalid Gfx950AttentionDenseSpec: "
                "dropout is not supported with kv_segments > 1"))
        return 1;
    const char* const invalid_prefix = "unsupported gfx950 attention_dense spec: invalid "
                                       "Gfx950AttentionDenseSpec: ";
    Spec both_forms = dropout;
    both_forms.dropout_mask = true;
    if(!refused(b,
                &both_forms,
                nullptr,
                ROCKE_ERR_VALUE,
                (std::string(invalid_prefix) + "dropout and dropout_mask are exclusive").c_str()))
        return 1;
    for(const Spec* form : {&dropout, &dropout_mask})
    {
        Spec fp8 = *form;
        fp8.kv_storage_dtype = "fp8e4m3";
        const char* name = form->dropout_mask ? "dropout_mask" : "dropout";
        if(!refused(b,
                    &fp8,
                    nullptr,
                    ROCKE_ERR_VALUE,
                    (std::string(invalid_prefix) + name + " is not supported with fp8 KV storage")
                        .c_str()))
            return 1;
    }
    for(const Spec* spec : {&dropout, &dropout_mask})
    {
        const bool mask = spec->dropout_mask;
        auto* built = rocke_gfx950_build_attention_dense_new(&b, spec, "gfx950");
        const auto ir = snapshot(b, built, mask ? "dropout_mask" : "dropout");
        rocke_ir_builder_free(&b);
        if(!ir || !applies_dropout(ir.get(), mask))
        {
            std::fprintf(
                stderr, "%s IR does not apply dropout to P\n", mask ? "dropout_mask" : "dropout");
            return 1;
        }
    }

    if(!one_row_issue_has_no_lane_row(b))
        return 1;

    for(const Spec* seed : {&grid, &persistent})
    {
        Spec tile = *seed;
        tile.base.block_n = 288;
        if(!capacity_refused(b, tile))
            return 1;
        tile.base.block_n = seed->base.block_n;
        tile.base.head_size = 160;
        if(!capacity_refused(b, tile))
            return 1;
    }

    auto* kernel = rocke_gfx950_build_attention_dense_new(&b, &grid, nullptr);
    const auto grid_ir = snapshot(b, kernel, "ordinary");
    rocke_ir_builder_free(&b);
    kernel = rocke_gfx950_build_attention_dense_new(&b, &persistent, "gfx950");
    const auto persistent_ir = snapshot(b, kernel, "persistent after ordinary");
    rocke_ir_builder_free(&b);
    if(!grid_ir || !persistent_ir || !scheduled_as(grid_ir.get(), false)
       || !scheduled_as(persistent_ir.get(), true))
    {
        std::fprintf(stderr,
                     "ordinary/persistent IR lacks expected attention math or grid schedule\n");
        return 1;
    }

    // Rebuild ordinary after persistent on the same thread while another
    // thread builds its first (persistent) kernel in independent storage.
    rocke_ir_builder_t peer;
    rocke_kernel_def_t* retained = nullptr;
    std::latch start(2);
    std::thread worker([&] {
        start.arrive_and_wait();
        retained = rocke_gfx950_build_attention_dense_new(&peer, &persistent, nullptr);
    });
    start.arrive_and_wait();
    kernel = rocke_gfx950_build_attention_dense_new(&b, &grid, "gfx950");
    worker.join();
    const auto rebuilt = snapshot(b, kernel, "concurrent ordinary");
    rocke_ir_builder_free(&b);
    // The peer's returned kernel must still be usable after both its thread
    // has exited and the ordinary arena has been destroyed.
    const auto surviving = snapshot(peer, retained, "retained persistent");
    rocke_ir_builder_free(&peer);
    if(!rebuilt || std::strcmp(grid_ir.get(), rebuilt.get()) != 0)
    {
        std::fprintf(stderr, "ordinary IR changed after arena reuse/concurrent build\n");
        return 1;
    }
    if(!surviving || std::strcmp(persistent_ir.get(), surviving.get()) != 0)
    {
        std::fprintf(stderr, "retained persistent IR differs from sequential build\n");
        return 1;
    }
    return 0;
}
