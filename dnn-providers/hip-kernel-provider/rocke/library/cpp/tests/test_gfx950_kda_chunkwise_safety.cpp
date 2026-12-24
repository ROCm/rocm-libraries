// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "rocke/instance_gfx950_kda_chunkwise.h"
#include "rocke/ir_serialize.h"

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>

namespace
{

bool check(bool cond, const char* msg)
{
    if(!cond)
        std::fprintf(stderr, "FAIL: %s\n", msg);
    return cond;
}

// A validator refusal must carry exactly `want`, so a guard that is removed or
// reworded cannot pass on some later check's refusal.
bool check_reason(bool valid, const char* reason, const char* want, const char* label)
{
    const bool ok = !valid && std::strcmp(reason, want) == 0;
    if(!ok)
        std::fprintf(stderr,
                     "FAIL [%s]: valid=%d reason='%s', want '%s'\n",
                     label,
                     int(valid),
                     reason,
                     want);
    return ok;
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

    auto prep = rocke_gfx950_kda_chunk_prep_spec_default();
    auto fused = rocke_gfx950_kda_chunk_fused_spec_default();
    auto scan = rocke_gfx950_kda_chunk_scan_spec_default();
    ok &= check(rocke_build_gfx950_kda_chunk_prep_new(nullptr, &prep, "gfx950") == nullptr,
                "prep build null builder");
    ok &= check(rocke_build_gfx950_kda_chunk_fused_new(nullptr, &fused, "gfx950") == nullptr,
                "fused build null builder");
    ok &= check(rocke_build_gfx950_kda_chunk_scan_new(nullptr, &scan, "gfx950") == nullptr,
                "scan build null builder");

    rocke_ir_builder_t b;
    ok &= check_builder_refusal(
        b, rocke_build_gfx950_kda_chunk_prep_new(&b, nullptr, "gfx950"), "prep build null spec");
    ok &= check_builder_refusal(
        b, rocke_build_gfx950_kda_chunk_fused_new(&b, nullptr, "gfx950"), "fused build null spec");
    ok &= check_builder_refusal(
        b, rocke_build_gfx950_kda_chunk_scan_new(&b, nullptr, "gfx950"), "scan build null spec");

    char reason[256] = {};
    ok &= check(!rocke_gfx950_kda_is_valid_spec(nullptr, "gfx950", reason, sizeof(reason))
                    && reason[0] != '\0',
                "is_valid_spec null spec");
    reason[0] = '\0';
    ok &= check(!rocke_gfx950_kda_is_valid_fused_spec(nullptr, "gfx950", reason, sizeof(reason))
                    && reason[0] != '\0',
                "is_valid_fused_spec null spec");
    reason[0] = '\0';
    ok &= check(!rocke_gfx950_kda_is_valid_scan_spec(nullptr, "gfx950", reason, sizeof(reason))
                    && reason[0] != '\0',
                "is_valid_scan_spec null spec");

    auto bad_prep = prep;
    bad_prep.tile.tile_atom_m = 99;
    ok &= check(rocke_gfx950_kda_chunk_prep_spec_atom(&bad_prep) == nullptr,
                "prep atom invalid tile_atom_m");
    ok &= check(rocke_gfx950_kda_chunk_prep_spec_k_steps(&bad_prep) == -1,
                "prep k_steps invalid tile_atom_m");

    auto bad_fused = fused;
    bad_fused.tile.tile_atom_m = 99;
    bad_fused.tile.scan_atom_m = 99;
    ok &= check(rocke_gfx950_kda_chunk_fused_spec_atom(&bad_fused) == nullptr,
                "fused atom invalid tile_atom_m");
    ok &= check(rocke_gfx950_kda_chunk_fused_spec_scan_atom(&bad_fused) == nullptr,
                "fused scan_atom invalid scan_atom_m");
    ok &= check(rocke_gfx950_kda_chunk_fused_spec_state_tiles(&bad_fused) == -1,
                "fused state_tiles invalid scan_atom_m");

    auto bad_scan = scan;
    bad_scan.tile.tile_atom_m = 99;
    bad_scan.tile.scan_atom_m = 99;
    ok &= check(rocke_gfx950_kda_chunk_scan_spec_atom(&bad_scan) == nullptr,
                "scan atom invalid tile_atom_m");
    ok &= check(rocke_gfx950_kda_chunk_scan_spec_scan_atom(&bad_scan) == nullptr,
                "scan scan_atom invalid scan_atom_m");
    ok &= check(rocke_gfx950_kda_chunk_scan_spec_state_tiles(&bad_scan) == -1,
                "scan state_tiles invalid scan_atom_m");

    ok &= check(rocke_gfx950_kda_tile_spec_wave_size(nullptr) == -1, "wave_size null");
    ok &= check(rocke_gfx950_kda_tile_spec_num_waves(nullptr) == -1, "num_waves null");
    ok &= check(!rocke_gfx950_kda_tile_spec_name_parts(nullptr, nullptr, nullptr),
                "name_parts null");
    ok &= check(rocke_gfx950_kda_chunk_prep_spec_lds_bytes(nullptr) == -1, "prep lds_bytes null");
    ok &= check(rocke_gfx950_kda_chunk_fused_spec_lds_bytes(nullptr, reason, sizeof(reason)) == -1,
                "fused lds_bytes null");
    ok &= check(rocke_gfx950_kda_chunk_scan_spec_lds_bytes(nullptr) == -1, "scan lds_bytes null");
    ok &= check(!rocke_gfx950_kda_chunk_prep_grid(&prep, 4, nullptr), "prep grid null out");
    ok &= check(!rocke_gfx950_kda_chunk_fused_grid(&fused, 4, nullptr), "fused grid null out");
    ok &= check(!rocke_gfx950_kda_chunk_scan_grid(&scan, 4, nullptr), "scan grid null out");

    char name_buf[64] = {};
    auto null_str_prep = prep;
    null_str_prep.dtype = nullptr;
    ok &= check(!rocke_gfx950_kda_is_valid_spec(&null_str_prep, "gfx950", reason, sizeof(reason)),
                "prep null dtype rejected");
    ok &= check(
        rocke_gfx950_kda_chunk_prep_spec_kernel_name(&null_str_prep, name_buf, sizeof(name_buf))
            != ROCKE_OK,
        "prep kernel_name null dtype rejected");
    null_str_prep = prep;
    null_str_prep.name = nullptr;
    ok &= check(
        rocke_gfx950_kda_chunk_prep_spec_kernel_name(&null_str_prep, name_buf, sizeof(name_buf))
            != ROCKE_OK,
        "prep kernel_name null name rejected");
    null_str_prep = prep;
    null_str_prep.gate_kind = nullptr;
    ok &= check(!rocke_gfx950_kda_is_valid_spec(&null_str_prep, "gfx950", reason, sizeof(reason)),
                "prep null gate_kind rejected");
    ok &= check(
        rocke_gfx950_kda_chunk_prep_spec_kernel_name(&null_str_prep, name_buf, sizeof(name_buf))
            != ROCKE_OK,
        "prep kernel_name null gate_kind rejected");

    return ok;
}

bool test_integer_overflow_rejections()
{
    bool ok = true;
    char reason[512] = {};
    rocke_ir_builder_t b;

    // 1. 2 * head_k would overflow 32-bit signed int for head_k = 1 << 30.
    auto prep_big_dk = rocke_gfx950_kda_chunk_prep_spec_default();
    prep_big_dk.head_k = 1 << 30;
    ok &= check(!rocke_gfx950_kda_is_valid_spec(&prep_big_dk, "gfx950", reason, sizeof(reason)),
                "prep huge head_k rejected");
    ok &= check(std::string_view(reason).find("block_size") != std::string_view::npos,
                "prep huge head_k reports block_size reason");
    ok &= check_builder_refusal(b,
                                rocke_build_gfx950_kda_chunk_prep_new(&b, &prep_big_dk, "gfx950"),
                                "prep huge head_k build");

    // 2. Huge pad_dk (aligned to 8) would overflow 32-bit LDS calculation.
    auto prep_big_pad = rocke_gfx950_kda_chunk_prep_spec_default();
    prep_big_pad.tile.pad_dk = INT_MAX - 7;
    ok &= check(rocke_gfx950_kda_chunk_prep_spec_lds_bytes(&prep_big_pad) == -1,
                "prep lds_bytes detects 32-bit overflow");
    reason[0] = '\0';
    ok &= check(!rocke_gfx950_kda_is_valid_spec(&prep_big_pad, "gfx950", reason, sizeof(reason)),
                "prep huge pad_dk rejected by validator");
    ok &= check(std::string_view(reason).find("LDS") != std::string_view::npos
                    || std::string_view(reason).find("overflow") != std::string_view::npos,
                "prep huge pad_dk reason mentions LDS or overflow");
    ok &= check_builder_refusal(b,
                                rocke_build_gfx950_kda_chunk_prep_new(&b, &prep_big_pad, "gfx950"),
                                "prep huge pad_dk build");

    // 3. Fused non-overlay and overlay LDS overflow checks.
    auto fused_big_pad = rocke_gfx950_kda_chunk_fused_spec_default();
    fused_big_pad.tile.pad_dk = INT_MAX - 7;
    reason[0] = '\0';
    ok &= check(rocke_gfx950_kda_chunk_fused_spec_lds_bytes(&fused_big_pad, reason, sizeof(reason))
                        == -1
                    && reason[0] != '\0',
                "fused lds_bytes detects overflow");
    ok &= check(
        !rocke_gfx950_kda_is_valid_fused_spec(&fused_big_pad, "gfx950", reason, sizeof(reason)),
        "fused huge pad_dk rejected");
    ok &= check_builder_refusal(
        b,
        rocke_build_gfx950_kda_chunk_fused_new(&b, &fused_big_pad, "gfx950"),
        "fused huge pad_dk build");

    auto fused_ovl_big = rocke_gfx950_kda_chunk_fused_spec_default();
    fused_ovl_big.tile = rocke_gfx950_kda_tile_spec_default();
    fused_ovl_big.tile.pad_dk = INT_MAX - 7;
    fused_ovl_big.prefetch_inputs = false;
    fused_ovl_big.overlay_lds = true;
    reason[0] = '\0';
    ok &= check(rocke_gfx950_kda_chunk_fused_spec_lds_bytes(&fused_ovl_big, reason, sizeof(reason))
                        == -1
                    && reason[0] != '\0',
                "fused overlay lds_bytes detects overflow");
    ok &= check(
        !rocke_gfx950_kda_is_valid_fused_spec(&fused_ovl_big, "gfx950", reason, sizeof(reason)),
        "fused overlay huge pad_dk rejected");

    // 4. Scan LDS overflow and non-positive min_occupancy checks.
    auto scan_big_pad = rocke_gfx950_kda_chunk_scan_spec_default();
    scan_big_pad.tile.pad_dk = INT_MAX - 7;
    ok &= check(rocke_gfx950_kda_chunk_scan_spec_lds_bytes(&scan_big_pad) == -1,
                "scan lds_bytes detects overflow");
    ok &= check(
        !rocke_gfx950_kda_is_valid_scan_spec(&scan_big_pad, "gfx950", reason, sizeof(reason)),
        "scan huge pad_dk rejected");
    ok &= check_builder_refusal(b,
                                rocke_build_gfx950_kda_chunk_scan_new(&b, &scan_big_pad, "gfx950"),
                                "scan huge pad_dk build");

    auto scan_bad_occ = rocke_gfx950_kda_chunk_scan_spec_default();
    scan_bad_occ.min_occupancy = 0;
    ok &= check_reason(
        rocke_gfx950_kda_is_valid_scan_spec(&scan_bad_occ, "gfx950", reason, sizeof(reason)),
        reason,
        "min_occupancy (0) must be positive",
        "scan min_occupancy=0 rejected");
    scan_bad_occ.min_occupancy = -1;
    ok &= check_reason(
        rocke_gfx950_kda_is_valid_scan_spec(&scan_bad_occ, "gfx950", reason, sizeof(reason)),
        reason,
        "min_occupancy (-1) must be positive",
        "scan min_occupancy=-1 rejected");

    // 5. Negative / zero head_k in prep must never divide by zero or pass.
    auto prep_zero_dk = rocke_gfx950_kda_chunk_prep_spec_default();
    prep_zero_dk.head_k = 0;
    ok &= check_reason(
        rocke_gfx950_kda_is_valid_spec(&prep_zero_dk, "gfx950", reason, sizeof(reason)),
        reason,
        "block_size (256) must be a multiple of head_k (0), at least 2x, for the grouped "
        "cumulative sum",
        "prep head_k=0 rejected");
    prep_zero_dk.head_k = -16;
    ok &= check_reason(
        rocke_gfx950_kda_is_valid_spec(&prep_zero_dk, "gfx950", reason, sizeof(reason)),
        reason,
        "block_size (256) must be a multiple of head_k (-16), at least 2x, for the grouped "
        "cumulative sum",
        "prep head_k=-16 rejected");
    // 6. Scan grid 64-bit -> 32-bit int narrowing overflow must return false without writing out[].
    auto scan_ovf_grid = rocke_gfx950_kda_chunk_scan_spec_default();
    scan_ovf_grid.value_splits = 8;
    int grid_sentinel[3] = {11, 22, 33};
    ok &= check(!rocke_gfx950_kda_chunk_scan_grid(&scan_ovf_grid, INT_MAX, grid_sentinel),
                "scan grid bh=INT_MAX value_splits=8 rejected");
    ok &= check(grid_sentinel[0] == 11 && grid_sentinel[1] == 22 && grid_sentinel[2] == 33,
                "scan grid overflow leaves out[] untouched");
    ok &= check(!rocke_gfx950_kda_chunk_scan_grid(&scan_ovf_grid, INT_MIN, grid_sentinel),
                "scan grid bh=INT_MIN value_splits=8 rejected");
    ok &= check(grid_sentinel[0] == 11 && grid_sentinel[1] == 22 && grid_sentinel[2] == 33,
                "scan grid negative overflow leaves out[] untouched");

    return ok;
}

bool test_oversized_kernel_name_handling()
{
    bool ok = true;
    const std::string huge_prefix(1200, 'k');
    char small_buf[8] = {'X', 'X', 'X', 'X', 'X', 'X', 'X', '\0'};
    char large_buf[2048] = {};
    rocke_ir_builder_t b;

    auto prep = rocke_gfx950_kda_chunk_prep_spec_default();
    auto fused = rocke_gfx950_kda_chunk_fused_spec_default();
    auto scan = rocke_gfx950_kda_chunk_scan_spec_default();

    ok &= check(rocke_gfx950_kda_chunk_prep_spec_kernel_name(&prep, small_buf, sizeof(small_buf))
                        == ROCKE_ERR_VALUE
                    && small_buf[0] == '\0',
                "prep kernel_name rejects undersized buffer");
    ok &= check(rocke_gfx950_kda_chunk_fused_spec_kernel_name(&fused, small_buf, sizeof(small_buf))
                        == ROCKE_ERR_VALUE
                    && small_buf[0] == '\0',
                "fused kernel_name rejects undersized buffer");
    ok &= check(rocke_gfx950_kda_chunk_scan_spec_kernel_name(&scan, small_buf, sizeof(small_buf))
                        == ROCKE_ERR_VALUE
                    && small_buf[0] == '\0',
                "scan kernel_name rejects undersized buffer");
    ok &= check(rocke_gfx950_kda_chunk_prep_spec_kernel_name(&prep, nullptr, 128)
                    == ROCKE_ERR_VALUE,
                "prep kernel_name rejects null buffer");
    ok &= check(rocke_gfx950_kda_chunk_prep_spec_kernel_name(&prep, small_buf, 0)
                    == ROCKE_ERR_VALUE,
                "prep kernel_name rejects zero cap");

    prep.name = huge_prefix.c_str();
    fused.name = huge_prefix.c_str();
    scan.name = huge_prefix.c_str();

    ok &= check(rocke_gfx950_kda_chunk_prep_spec_kernel_name(&prep, large_buf, sizeof(large_buf))
                    == ROCKE_ERR_VALUE,
                "prep oversized name rejected");
    ok &= check(rocke_gfx950_kda_chunk_fused_spec_kernel_name(&fused, large_buf, sizeof(large_buf))
                    == ROCKE_ERR_VALUE,
                "fused oversized name rejected");
    ok &= check(rocke_gfx950_kda_chunk_scan_spec_kernel_name(&scan, large_buf, sizeof(large_buf))
                    == ROCKE_ERR_VALUE,
                "scan oversized name rejected");

    ok &= check_builder_refusal(
        b, rocke_build_gfx950_kda_chunk_prep_new(&b, &prep, "gfx950"), "prep oversized name build");
    ok &= check_builder_refusal(b,
                                rocke_build_gfx950_kda_chunk_fused_new(&b, &fused, "gfx950"),
                                "fused oversized name build");
    ok &= check_builder_refusal(
        b, rocke_build_gfx950_kda_chunk_scan_new(&b, &scan, "gfx950"), "scan oversized name build");

    return ok;
}

bool test_valid_smoke_and_host_helpers()
{
    bool ok = true;
    auto prep = rocke_gfx950_kda_chunk_prep_spec_default();
    auto fused = rocke_gfx950_kda_chunk_fused_spec_default();
    auto scan = rocke_gfx950_kda_chunk_scan_spec_default();

    char name_buf[256] = {};
    ok &= check(rocke_gfx950_kda_chunk_prep_spec_kernel_name(&prep, name_buf, sizeof(name_buf))
                        == ROCKE_OK
                    && name_buf[0] != '\0',
                "prep valid kernel_name");
    ok &= check(rocke_gfx950_kda_chunk_fused_spec_kernel_name(&fused, name_buf, sizeof(name_buf))
                        == ROCKE_OK
                    && name_buf[0] != '\0',
                "fused valid kernel_name");
    ok &= check(rocke_gfx950_kda_chunk_scan_spec_kernel_name(&scan, name_buf, sizeof(name_buf))
                        == ROCKE_OK
                    && name_buf[0] != '\0',
                "scan valid kernel_name");

    int grid[3] = {};
    ok &= check(rocke_gfx950_kda_chunk_prep_grid(&prep, 7, grid) && grid[0] == 7 && grid[1] == 1
                    && grid[2] == 1,
                "prep valid grid");
    ok &= check(rocke_gfx950_kda_chunk_fused_grid(&fused, 5, grid) && grid[0] == 5 && grid[1] == 1
                    && grid[2] == 1,
                "fused valid grid");
    scan.value_splits = 4;
    ok &= check(rocke_gfx950_kda_chunk_scan_grid(&scan, 3, grid) && grid[0] == 12 && grid[1] == 1
                    && grid[2] == 1,
                "scan valid grid with value_splits=4");
    scan.value_splits = 1;

    const char** parts = nullptr;
    int n_parts = 0;
    ok &= check(rocke_gfx950_kda_tile_spec_name_parts(&prep.tile, &parts, &n_parts) && n_parts > 0
                    && parts != nullptr,
                "tile name_parts valid");
    if(parts != nullptr)
    {
        for(int i = 0; i < n_parts; ++i)
            std::free(const_cast<char*>(parts[i]));
        std::free(parts);
    }

    auto build_and_serialize = [&](auto* k, rocke_ir_builder_t& b, const char* label) {
        char* text = nullptr;
        bool step_ok = check(k != nullptr && rocke_ir_builder_ok(&b), label);
        if(step_ok)
            step_ok &= check(rocke_ir_serialize(k, &text) == ROCKE_OK && text != nullptr
                                 && text[0] != '\0',
                             label);
        std::free(text);
        rocke_ir_builder_free(&b);
        return step_ok;
    };

    rocke_ir_builder_t b;
    ok &= build_and_serialize(
        rocke_build_gfx950_kda_chunk_prep_new(&b, &prep, "gfx950"), b, "prep valid build");
    auto gdn_prep = prep;
    gdn_prep.raw_inputs = true;
    gdn_prep.fuse_qk_l2norm = true;
    gdn_prep.fuse_gate = true;
    gdn_prep.fuse_beta_sigmoid = true;
    gdn_prep.has_dt_bias = true;
    gdn_prep.gate_kind = "gdn";
    gdn_prep.kv_group = 2;
    ok &= build_and_serialize(
        rocke_build_gfx950_kda_chunk_prep_new(&b, &gdn_prep, "gfx950"), b, "gdn prep valid build");
    ok &= build_and_serialize(
        rocke_build_gfx950_kda_chunk_fused_new(&b, &fused, "gfx950"), b, "fused valid build");
    ok &= build_and_serialize(
        rocke_build_gfx950_kda_chunk_scan_new(&b, &scan, "gfx950"), b, "scan valid build");

    return ok;
}

} // namespace

int main()
{
    bool ok = true;
    ok &= test_null_and_nothrow_boundaries();
    ok &= test_integer_overflow_rejections();
    ok &= test_oversized_kernel_name_handling();
    ok &= test_valid_smoke_and_host_helpers();
    if(!ok)
        return 1;
    std::puts("test_gfx950_kda_chunkwise_safety: PASS");
    return 0;
}
