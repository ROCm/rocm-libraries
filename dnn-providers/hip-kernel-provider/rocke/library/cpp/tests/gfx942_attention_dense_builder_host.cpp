// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "../instances/gfx942/attention_dense_internal.hpp"
#include "rocke/error_boundary.hpp"
#include "rocke/instance_gfx942_attention_dense_builder.h"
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
using Spec = rocke_gfx942_attention_dense_spec_t;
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
    return check_refusal(b, rocke_gfx942_build_attention_dense_new(&b, spec, arch), status, prefix);
}

// Public spec admission already rejects these tiles. Enter the native body
// directly, under the same error boundary, as a defense-in-depth test of its
// own storage limit.
bool capacity_refused(rocke_ir_builder_t& b, const Spec& spec)
{
    auto* kernel = ckc::guard_builder(&b, [&]() -> rocke_kernel_def_t* {
        if(rocke_ir_builder_init(&b, "tile_capacity") != ROCKE_OK)
            return nullptr;
        rocke_dense_gfx942::build_single_buffer(&b, spec);
        return rocke_ir_builder_kernel(&b);
    });
    return check_refusal(
        b, kernel, ROCKE_ERR_VALUE, "gfx942 dense: tile exceeds native builder capacity");
}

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
    constexpr std::string_view id = "gpu.block_id";
    const auto first = ir.find(id);
    return ir.find("mfma_f32_32x32x8_bf16") != ir.npos && first != ir.npos
           && (ir.find(id, first + id.size()) == ir.npos) == persistent;
}
} // namespace

int main()
{
    Spec grid = rocke_gfx942_attention_dense_spec_default();
    grid.base.batch = 1;
    grid.base.num_query_heads = 16;
    grid.base.num_kv_heads = 4;
    grid.base.seqlen_q = grid.base.seqlen_kv = 512;
    grid.base.head_size = 64;
    grid.base.block_m = 256;
    grid.base.block_n = 128;
    grid.base.dtype = "bf16";
    grid.base.causal = false;
    Spec persistent = grid;
    persistent.base.head_size = 128;
    persistent.base.block_n = 64;
    persistent.base.causal = true;
    persistent.base.persistent = true;
    persistent.base.num_persistent = 304;
    persistent.lds_num_buffers = 2;
    persistent.v_reg_prefetch = true;

    rocke_ir_builder_t b;
    Spec invalid = grid;
    invalid.base.head_size = 63;
    if(!refused(b,
                &invalid,
                "gfx950",
                ROCKE_ERR_NOTIMPL,
                "kernels.gfx942.attention_dense is gfx942-only (got gfx950)")
       || !refused(
           b,
           &invalid,
           "gfx942",
           ROCKE_ERR_VALUE,
           "unsupported gfx942 attention_dense spec: gfx942 attention_dense scope is D[64, 128]")
       || !refused(b,
                   nullptr,
                   nullptr,
                   ROCKE_ERR_VALUE,
                   "unsupported gfx942 attention_dense spec: spec must be an AttentionDenseSpec"))
        return 1;
    Spec unsupported = grid;
    unsupported.kv_segments = 0;
    if(!refused(b,
                &unsupported,
                nullptr,
                ROCKE_ERR_VALUE,
                "unsupported gfx942 attention_dense spec: kv_segments"))
        return 1;
    // Opt-in qk_lookahead=True is admitted by spec validation/supports (64 KiB LDS)
    // and must be refused loudly by the C++ builder until the follow-up builder port lands.
    Spec qkla = persistent;
    qkla.base.persist_decode = "xcd_local";
    qkla.causal_diag_split = true;
    qkla.lds_row_pad = 0;
    qkla.qk_lookahead = true;
    if(!refused(b, &qkla, "gfx942", ROCKE_ERR_NOTIMPL, "NOT_YET_IMPLEMENTED"))
        return 1;

    // The dropout refusals come from the shared form check and from qk_lookahead.
    const std::string invalid_prefix
        = "unsupported gfx942 attention_dense spec: invalid Gfx942AttentionDenseSpec: ";
    Spec both_forms = grid;
    both_forms.dropout = both_forms.dropout_mask = true;
    if(!refused(b,
                &both_forms,
                nullptr,
                ROCKE_ERR_VALUE,
                (invalid_prefix + "dropout and dropout_mask are exclusive").c_str()))
        return 1;
    for(const bool mask : {false, true})
    {
        const std::string name = mask ? "dropout_mask" : "dropout";
        Spec form = grid;
        (mask ? form.dropout_mask : form.dropout) = true;
        Spec split = form;
        split.kv_segments = 2;
        Spec fp8 = form;
        fp8.kv_storage_dtype = "fp8e4m3";
        Spec lookahead = qkla;
        (mask ? lookahead.dropout_mask : lookahead.dropout) = true;
        if(!refused(b,
                    &split,
                    nullptr,
                    ROCKE_ERR_VALUE,
                    (invalid_prefix + name + " is not supported with kv_segments > 1").c_str())
           || !refused(b,
                       &fp8,
                       nullptr,
                       ROCKE_ERR_VALUE,
                       (invalid_prefix + name + " is not supported with fp8 KV storage").c_str())
           || !refused(b,
                       &lookahead,
                       nullptr,
                       ROCKE_ERR_VALUE,
                       "unsupported gfx942 attention_dense spec: NOT_YET_IMPLEMENTED: "
                       "qk_lookahead does not draw dropout"))
            return 1;
    }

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

    auto* kernel = rocke_gfx942_build_attention_dense_new(&b, &grid, nullptr);
    const auto grid_ir = snapshot(b, kernel, "ordinary");
    rocke_ir_builder_free(&b);
    kernel = rocke_gfx942_build_attention_dense_new(&b, &persistent, "gfx942");
    const auto persistent_ir = snapshot(b, kernel, "persistent after ordinary");
    rocke_ir_builder_free(&b);
    if(!grid_ir || !persistent_ir || !scheduled_as(grid_ir.get(), false)
       || !scheduled_as(persistent_ir.get(), true))
    {
        std::fprintf(stderr,
                     "ordinary/persistent IR lacks expected attention math or grid schedule\n");
        return 1;
    }

    rocke_ir_builder_t peer;
    rocke_kernel_def_t* retained = nullptr;
    std::latch start(2);
    std::thread worker([&] {
        start.arrive_and_wait();
        retained = rocke_gfx942_build_attention_dense_new(&peer, &persistent, nullptr);
    });
    start.arrive_and_wait();
    kernel = rocke_gfx942_build_attention_dense_new(&b, &grid, "gfx942");
    worker.join();
    const auto rebuilt = snapshot(b, kernel, "concurrent ordinary");
    rocke_ir_builder_free(&b);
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
