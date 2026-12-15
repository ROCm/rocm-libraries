// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "rocke/instance_gfx950_gdn_decode.h"
#include "rocke/ir_serialize.h"

#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace
{

bool check(bool cond, const char* msg)
{
    if(!cond)
        std::fprintf(stderr, "FAIL: %s\n", msg);
    return cond;
}

bool check_builder_refusal(rocke_ir_builder_t& b, rocke_kernel_def_t* k, const char* label)
{
    const bool ok = (k == nullptr) && !rocke_ir_builder_ok(&b)
                    && rocke_ir_builder_error(&b) != nullptr
                    && rocke_ir_builder_error(&b)[0] != '\0';
    if(!ok)
    {
        std::fprintf(stderr,
                     "FAIL [%s]: expected refusal, got k=%p ok=%d err='%s'\n",
                     label,
                     static_cast<void*>(k),
                     int(rocke_ir_builder_ok(&b)),
                     rocke_ir_builder_error(&b) ? rocke_ir_builder_error(&b) : "");
    }
    rocke_ir_builder_free(&b);
    return ok;
}

bool test_null_and_nothrow_boundaries()
{
    bool ok = true;
    auto spec = rocke_gfx950_gdn_decode_spec_default();
    char reason[256] = {};
    char buf[128] = {};
    int grid[3] = {0, 0, 0};

    // NULL builder
    ok &= check(rocke_build_gfx950_gdn_decode_new(nullptr, &spec, "gfx950") == nullptr,
                "build null builder");

    // NULL spec on builder
    rocke_ir_builder_t b;
    ok &= check_builder_refusal(
        b, rocke_build_gfx950_gdn_decode_new(&b, nullptr, "gfx950"), "build null spec");

    // NULL spec on validity & queries
    ok &= check(!rocke_gfx950_gdn_decode_is_valid_spec(nullptr, "gfx950", reason, sizeof(reason))
                    && reason[0] != '\0',
                "is_valid_spec null spec");
    ok &= check(rocke_gfx950_gdn_decode_spec_block_size(nullptr) == -1, "block_size null");
    ok &= check(rocke_gfx950_gdn_decode_spec_v_per_k_head(nullptr) == -1, "v_per_k_head null");
    ok &= check(rocke_gfx950_gdn_decode_spec_conv_dim(nullptr) == -1, "conv_dim null");
    ok &= check(rocke_gfx950_gdn_decode_spec_rows_per_lane(nullptr) == -1, "rows_per_lane null");
    ok &= check(rocke_gfx950_gdn_decode_register_demand(nullptr) == -1, "register_demand null");
    reason[0] = '\0';
    ok &= check(rocke_gfx950_gdn_decode_register_budget(nullptr, "gfx950", reason, sizeof(reason))
                    == -1,
                "register_budget null");
    ok &= check(rocke_gfx950_gdn_decode_register_error(nullptr, "gfx950") == nullptr,
                "register_error null");

    ok &= check(!rocke_gfx950_gdn_decode_spec_dpp_reduce_on(nullptr), "dpp_reduce_on null");
    ok &= check(!rocke_gfx950_gdn_decode_spec_xcd_remap_on(nullptr), "xcd_remap_on null");
    ok &= check(!rocke_gfx950_gdn_decode_spec_stream_rows_on(nullptr), "stream_rows_on null");
    ok &= check(!rocke_gfx950_gdn_decode_spec_interleave_cols_on(nullptr),
                "interleave_cols_on null");
    ok &= check(!rocke_gfx950_gdn_decode_spec_state_saddr_on(nullptr), "state_saddr_on null");
    ok &= check(!rocke_gfx950_gdn_decode_dpp_reduce_applies(nullptr), "dpp_reduce_applies null");
    ok &= check(!rocke_gfx950_gdn_decode_xcd_remap_applies(nullptr), "xcd_remap_applies null");
    ok &= check(!rocke_gfx950_gdn_decode_stream_rows_applies(nullptr), "stream_rows_applies null");
    ok &= check(!rocke_gfx950_gdn_decode_interleave_cols_applies(nullptr),
                "interleave_cols_applies null");
    ok &= check(!rocke_gfx950_gdn_decode_state_saddr_applies(nullptr), "state_saddr_applies null");
    ok &= check(!rocke_gfx950_gdn_decode_row_loads_applies(nullptr), "row_loads_applies null");
    ok &= check(!rocke_gfx950_gdn_decode_auto_late_row_inputs(nullptr),
                "auto_late_row_inputs null");
    ok &= check(!rocke_gfx950_gdn_decode_late_row_inputs(nullptr), "late_row_inputs null");
    ok &= check(!rocke_gfx950_gdn_decode_row_loads_overrides(nullptr), "row_loads_overrides null");

    ok &= check(rocke_gfx950_gdn_decode_spec_kernel_name(nullptr, buf, sizeof(buf)) != ROCKE_OK,
                "kernel_name null spec");
    ok &= check(rocke_gfx950_gdn_decode_spec_kernel_name(&spec, nullptr, 0) != ROCKE_OK,
                "kernel_name null buf");
    ok &= check(rocke_gfx950_gdn_decode_spec_out_gate_activation(nullptr, buf, sizeof(buf))
                    != ROCKE_OK,
                "out_gate_activation null spec");
    ok &= check(!rocke_gfx950_gdn_decode_gdn_decode_grid(4, nullptr, grid, reason, sizeof(reason)),
                "grid null spec");
    ok &= check(!rocke_gfx950_gdn_decode_gdn_decode_grid(4, &spec, nullptr, reason, sizeof(reason)),
                "grid null out");

    // NULL string fields inside spec
    auto null_dtype = spec;
    null_dtype.dtype = nullptr;
    ok &= check(
        !rocke_gfx950_gdn_decode_is_valid_spec(&null_dtype, "gfx950", reason, sizeof(reason)),
        "null dtype rejected");
    ok &= check(rocke_gfx950_gdn_decode_spec_kernel_name(&null_dtype, buf, sizeof(buf)) != ROCKE_OK,
                "kernel_name null dtype rejected");

    auto null_state = spec;
    null_state.state_dtype = nullptr;
    ok &= check(
        !rocke_gfx950_gdn_decode_is_valid_spec(&null_state, "gfx950", reason, sizeof(reason)),
        "null state_dtype rejected");

    auto null_gate = spec;
    null_gate.gate_kind = nullptr;
    ok &= check(
        !rocke_gfx950_gdn_decode_is_valid_spec(&null_gate, "gfx950", reason, sizeof(reason)),
        "null gate_kind rejected");
    ok &= check(rocke_gfx950_gdn_decode_spec_out_gate_activation(&null_gate, buf, sizeof(buf))
                    != ROCKE_OK,
                "out_gate_activation null gate_kind rejected");

    auto null_name = spec;
    null_name.name = nullptr;
    ok &= check(
        !rocke_gfx950_gdn_decode_is_valid_spec(&null_name, "gfx950", reason, sizeof(reason)),
        "null name rejected");

    auto null_rl = spec;
    null_rl.row_loads = nullptr;
    ok &= check(!rocke_gfx950_gdn_decode_is_valid_spec(&null_rl, "gfx950", reason, sizeof(reason)),
                "null row_loads rejected");

    // Invalid gate_kind / arch no-throw boundaries
    auto bad_gate = spec;
    bad_gate.gate_kind = "bogus";
    ok &= check(rocke_gfx950_gdn_decode_spec_out_gate_activation(&bad_gate, buf, sizeof(buf))
                    != ROCKE_OK,
                "out_gate_activation bad gate_kind no-throw");
    ok &= check(rocke_gfx950_gdn_decode_register_budget(&spec, "gfx000", reason, sizeof(reason))
                    == -1,
                "register_budget unknown arch no-throw");
    ok &= check(rocke_gfx950_gdn_decode_register_error(&spec, "gfx000") == nullptr,
                "register_error unknown arch no-throw");

    return ok;
}

bool test_overflow_and_divzero_guards()
{
    bool ok = true;
    auto spec = rocke_gfx950_gdn_decode_spec_default();
    char reason[256] = {};
    int grid[3] = {0, 0, 0};

    // Division by zero caught safely across extern "C" boundaries
    auto zero_kh = spec;
    zero_kh.num_k_heads = 0;
    ok &= check(rocke_gfx950_gdn_decode_spec_v_per_k_head(&zero_kh) == -1,
                "v_per_k_head div-by-zero");

    auto zero_wtk = spec;
    zero_wtk.warp_threads_k = 0;
    ok &= check(rocke_gfx950_gdn_decode_spec_rows_per_lane(&zero_wtk) == -1, "rows_per_lane wtk=0");
    ok &= check(rocke_gfx950_gdn_decode_register_demand(&zero_wtk) == -1, "register_demand wtk=0");
    ok &= check(!rocke_gfx950_gdn_decode_stream_rows_applies(&zero_wtk),
                "stream_rows_applies wtk=0");

    auto zero_bpv = spec;
    zero_bpv.blocks_per_v_dim = 0;
    ok &= check(rocke_gfx950_gdn_decode_spec_rows_per_lane(&zero_bpv) == -1, "rows_per_lane bpv=0");

    // 32-bit int narrowing & 64-bit multiplication overflow guards
    auto huge_bs = spec;
    huge_bs.num_warps = INT_MAX;
    huge_bs.wave_size = 64;
    ok &= check(rocke_gfx950_gdn_decode_spec_block_size(&huge_bs) == -1,
                "block_size int32 overflow returns -1");
    ok &= check(!rocke_gfx950_gdn_decode_is_valid_spec(&huge_bs, "gfx950", reason, sizeof(reason)),
                "is_valid_spec rejects huge block_size");

    auto huge_conv = spec;
    huge_conv.num_k_heads = INT_MAX;
    huge_conv.head_k_dim = INT_MAX;
    ok &= check(rocke_gfx950_gdn_decode_spec_conv_dim(&huge_conv) == -1,
                "conv_dim overflow returns -1");

    // Grid overflow (int32 narrowing and int64 overflow)
    ok &= check(
        !rocke_gfx950_gdn_decode_gdn_decode_grid(INT_MAX, &spec, grid, reason, sizeof(reason)),
        "grid int32 overflow rejected");

    auto huge_vh = spec;
    huge_vh.num_v_heads = INT_MAX;
    huge_vh.blocks_per_v_dim = INT_MAX;
    ok &= check(
        !rocke_gfx950_gdn_decode_gdn_decode_grid(INT_MAX, &huge_vh, grid, reason, sizeof(reason)),
        "grid int64 overflow rejected");

    // NaN / -inf / 0.0 lower_bound on KDA fused gate
    for(double bad_lb : {0.0, 1.5, -static_cast<double>(INFINITY), static_cast<double>(NAN)})
    {
        auto kda = spec;
        kda.gate_kind = "kda";
        kda.fuse_gate = true;
        kda.lower_bound = bad_lb;
        rocke_ir_builder_t b;
        ok &= check_builder_refusal(
            b, rocke_build_gfx950_gdn_decode_new(&b, &kda, "gfx950"), "bad kda lower_bound");
    }

    return ok;
}

bool test_oversized_kernel_name_and_valid_smoke()
{
    bool ok = true;
    auto spec = rocke_gfx950_gdn_decode_spec_default();
    std::string long_prefix(1500, 'a');
    spec.name = long_prefix.c_str();

    // Small caller buffer must return error cleanly, not overflow.
    char small_buf[32] = {};
    ok &= check(rocke_gfx950_gdn_decode_spec_kernel_name(&spec, small_buf, sizeof(small_buf))
                    != ROCKE_OK,
                "oversized kernel_name small buffer rejected");

    // Sufficient caller buffer must succeed even > 1024 bytes.
    std::string big_buf(2048, '\0');
    ok &= check(rocke_gfx950_gdn_decode_spec_kernel_name(&spec, big_buf.data(), big_buf.size())
                    == ROCKE_OK,
                "oversized kernel_name large buffer succeeds");
    ok &= check(std::strlen(big_buf.c_str()) > 1500, "oversized kernel_name length preserved");

    // Valid default build + serialize smoke test + grid calculation
    auto dflt = rocke_gfx950_gdn_decode_spec_default();
    char reason[256] = {};
    ok &= check(rocke_gfx950_gdn_decode_is_valid_spec(&dflt, "gfx950", reason, sizeof(reason)),
                "default spec valid");

    int grid[3] = {0, 0, 0};
    ok &= check(rocke_gfx950_gdn_decode_gdn_decode_grid(4, &dflt, grid, reason, sizeof(reason)),
                "default grid valid");
    ok &= check(grid[0] == 4 * 32 * 8 && grid[1] == 1 && grid[2] == 1, "default grid values");

    rocke_ir_builder_t b;
    rocke_kernel_def_t* k = rocke_build_gfx950_gdn_decode_new(&b, &dflt, "gfx950");
    ok &= check(k != nullptr && rocke_ir_builder_ok(&b), "default build succeeds");
    char* ir = nullptr;
    ok &= check(rocke_ir_serialize(k, &ir) == ROCKE_OK && ir != nullptr && ir[0] != '\0',
                "default serialize succeeds");
    std::free(ir);
    rocke_ir_builder_free(&b);

    return ok;
}

} // namespace

int main()
{
    bool ok = true;
    ok &= test_null_and_nothrow_boundaries();
    ok &= test_overflow_and_divzero_guards();
    ok &= test_oversized_kernel_name_and_valid_smoke();
    if(!ok)
        return 1;
    std::printf("PASS: test_gfx950_gdn_decode_safety\n");
    return 0;
}
