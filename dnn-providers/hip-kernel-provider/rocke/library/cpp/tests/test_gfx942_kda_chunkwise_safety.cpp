// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "rocke/instance_gfx942_kda_chunkwise.h"
#include "rocke/ir_serialize.h"

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

#include "../instances/common/rocke_py_adapters.hpp"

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

    // Null builder pointers must return nullptr without crashing.
    auto prep = rocke_gfx942_kda_chunk_prep_spec_default();
    auto fused = rocke_gfx942_kda_chunk_fused_spec_default();
    auto scan = rocke_gfx942_kda_chunk_scan_spec_default();
    ok &= check(rocke_build_gfx942_kda_chunk_prep_new(nullptr, &prep, "gfx942") == nullptr,
                "prep build null builder");
    ok &= check(rocke_build_gfx942_kda_chunk_fused_new(nullptr, &fused, "gfx942") == nullptr,
                "fused build null builder");
    ok &= check(rocke_build_gfx942_kda_chunk_scan_new(nullptr, &scan, "gfx942") == nullptr,
                "scan build null builder");

    // Null specs to builders must return nullptr and set sticky error.
    rocke_ir_builder_t b;
    ok &= check_builder_refusal(
        b, rocke_build_gfx942_kda_chunk_prep_new(&b, nullptr, "gfx942"), "prep build null spec");
    ok &= check_builder_refusal(
        b, rocke_build_gfx942_kda_chunk_fused_new(&b, nullptr, "gfx942"), "fused build null spec");
    ok &= check_builder_refusal(
        b, rocke_build_gfx942_kda_chunk_scan_new(&b, nullptr, "gfx942"), "scan build null spec");

    // Null specs to validators must return false and populate reason.
    char reason[256] = {};
    ok &= check(!rocke_gfx942_kda_is_valid_spec(nullptr, "gfx942", reason, sizeof(reason))
                    && reason[0] != '\0',
                "is_valid_spec null spec");
    reason[0] = '\0';
    ok &= check(!rocke_gfx942_kda_is_valid_fused_spec(nullptr, "gfx942", reason, sizeof(reason))
                    && reason[0] != '\0',
                "is_valid_fused_spec null spec");
    reason[0] = '\0';
    ok &= check(!rocke_gfx942_kda_is_valid_scan_spec(nullptr, "gfx942", reason, sizeof(reason))
                    && reason[0] != '\0',
                "is_valid_scan_spec null spec");

    // Throwing atom/k_steps/state_tiles/lds_bytes entries must NOT let C++ exceptions escape.
    auto bad_prep = prep;
    bad_prep.tile.tile_atom_m = 99;
    ok &= check(rocke_gfx942_kda_chunk_prep_spec_atom(&bad_prep) == nullptr,
                "prep atom invalid tile_atom_m");
    ok &= check(rocke_gfx942_kda_chunk_prep_spec_k_steps(&bad_prep) == -1,
                "prep k_steps invalid tile_atom_m");

    auto bad_fused = fused;
    bad_fused.tile.tile_atom_m = 99;
    bad_fused.tile.scan_atom_m = 99;
    ok &= check(rocke_gfx942_kda_chunk_fused_spec_atom(&bad_fused) == nullptr,
                "fused atom invalid tile_atom_m");
    ok &= check(rocke_gfx942_kda_chunk_fused_spec_scan_atom(&bad_fused) == nullptr,
                "fused scan_atom invalid scan_atom_m");
    ok &= check(rocke_gfx942_kda_chunk_fused_spec_state_tiles(&bad_fused) == -1,
                "fused state_tiles invalid scan_atom_m");

    auto bad_scan = scan;
    bad_scan.tile.tile_atom_m = 99;
    bad_scan.tile.scan_atom_m = 99;
    ok &= check(rocke_gfx942_kda_chunk_scan_spec_atom(&bad_scan) == nullptr,
                "scan atom invalid tile_atom_m");
    ok &= check(rocke_gfx942_kda_chunk_scan_spec_scan_atom(&bad_scan) == nullptr,
                "scan scan_atom invalid scan_atom_m");
    ok &= check(rocke_gfx942_kda_chunk_scan_spec_state_tiles(&bad_scan) == -1,
                "scan state_tiles invalid scan_atom_m");

    // Null pointers on host helpers.
    ok &= check(rocke_gfx942_kda_tile_spec_wave_size(nullptr) == -1, "wave_size null");
    ok &= check(rocke_gfx942_kda_tile_spec_num_waves(nullptr) == -1, "num_waves null");
    ok &= check(!rocke_gfx942_kda_tile_spec_name_parts(nullptr, nullptr, nullptr),
                "name_parts null");
    ok &= check(rocke_gfx942_kda_chunk_prep_spec_lds_bytes(nullptr) == -1, "prep lds_bytes null");
    ok &= check(rocke_gfx942_kda_chunk_fused_spec_lds_bytes(nullptr, reason, sizeof(reason)) == -1,
                "fused lds_bytes null");
    ok &= check(rocke_gfx942_kda_chunk_scan_spec_lds_bytes(nullptr) == -1, "scan lds_bytes null");
    ok &= check(!rocke_gfx942_kda_chunk_prep_grid(&prep, 4, nullptr), "prep grid null out");
    ok &= check(!rocke_gfx942_kda_chunk_fused_grid(&fused, 4, nullptr), "fused grid null out");
    ok &= check(!rocke_gfx942_kda_chunk_scan_grid(&scan, 4, nullptr), "scan grid null out");

    // Null dtype/name fields must not crash std::string(nullptr).
    char name_buf[64] = {};
    auto null_str_prep = prep;
    null_str_prep.dtype = nullptr;
    ok &= check(!rocke_gfx942_kda_is_valid_spec(&null_str_prep, "gfx942", reason, sizeof(reason)),
                "prep null dtype rejected");
    ok &= check(
        rocke_gfx942_kda_chunk_prep_spec_kernel_name(&null_str_prep, name_buf, sizeof(name_buf))
            != ROCKE_OK,
        "prep kernel_name null dtype rejected");
    null_str_prep = prep;
    null_str_prep.name = nullptr;
    ok &= check(
        rocke_gfx942_kda_chunk_prep_spec_kernel_name(&null_str_prep, name_buf, sizeof(name_buf))
            != ROCKE_OK,
        "prep kernel_name null name rejected");

    return ok;
}

bool test_integer_overflow_rejections()
{
    bool ok = true;
    char reason[512] = {};
    rocke_ir_builder_t b;

    // 1. 2 * head_k would overflow 32-bit signed int for head_k = 1 << 30.
    auto prep_big_dk = rocke_gfx942_kda_chunk_prep_spec_default();
    prep_big_dk.head_k = 1 << 30;
    ok &= check(!rocke_gfx942_kda_is_valid_spec(&prep_big_dk, "gfx942", reason, sizeof(reason)),
                "prep huge head_k rejected");
    ok &= check(std::string_view(reason).find("block_size") != std::string_view::npos,
                "prep huge head_k reports block_size reason");
    ok &= check_builder_refusal(b,
                                rocke_build_gfx942_kda_chunk_prep_new(&b, &prep_big_dk, "gfx942"),
                                "prep huge head_k build");

    // 2. Huge pad_dk (aligned to 8) would overflow 32-bit LDS calculation.
    auto prep_big_pad = rocke_gfx942_kda_chunk_prep_spec_default();
    prep_big_pad.tile.pad_dk = INT_MAX - 7;
    ok &= check(rocke_gfx942_kda_chunk_prep_spec_lds_bytes(&prep_big_pad) == -1,
                "prep lds_bytes detects 32-bit overflow");
    reason[0] = '\0';
    ok &= check(!rocke_gfx942_kda_is_valid_spec(&prep_big_pad, "gfx942", reason, sizeof(reason)),
                "prep huge pad_dk rejected by validator");
    ok &= check(std::string_view(reason).find("LDS") != std::string_view::npos
                    || std::string_view(reason).find("overflow") != std::string_view::npos,
                "prep huge pad_dk reason mentions LDS or overflow");
    ok &= check_builder_refusal(b,
                                rocke_build_gfx942_kda_chunk_prep_new(&b, &prep_big_pad, "gfx942"),
                                "prep huge pad_dk build");

    // 3. Fused non-overlay and overlay LDS overflow checks.
    auto fused_big_pad = rocke_gfx942_kda_chunk_fused_spec_default();
    fused_big_pad.tile.pad_dk = INT_MAX - 7;
    reason[0] = '\0';
    ok &= check(rocke_gfx942_kda_chunk_fused_spec_lds_bytes(&fused_big_pad, reason, sizeof(reason))
                        == -1
                    && reason[0] != '\0',
                "fused lds_bytes detects overflow");
    ok &= check(
        !rocke_gfx942_kda_is_valid_fused_spec(&fused_big_pad, "gfx942", reason, sizeof(reason)),
        "fused huge pad_dk rejected");
    ok &= check_builder_refusal(
        b,
        rocke_build_gfx942_kda_chunk_fused_new(&b, &fused_big_pad, "gfx942"),
        "fused huge pad_dk build");

    auto fused_ovl_big = rocke_gfx942_kda_chunk_fused_spec_default();
    fused_ovl_big.head_k = 64;
    fused_ovl_big.head_v = 64;
    fused_ovl_big.tile.chunk = 32;
    fused_ovl_big.tile.pad_dk = INT_MAX - 7;
    fused_ovl_big.prefetch_inputs = false;
    fused_ovl_big.overlay_lds = true;
    reason[0] = '\0';
    ok &= check(rocke_gfx942_kda_chunk_fused_spec_lds_bytes(&fused_ovl_big, reason, sizeof(reason))
                        == -1
                    && reason[0] != '\0',
                "fused overlay lds_bytes detects overflow");
    ok &= check(
        !rocke_gfx942_kda_is_valid_fused_spec(&fused_ovl_big, "gfx942", reason, sizeof(reason)),
        "fused overlay huge pad_dk rejected");

    // 4. Scan LDS overflow and non-positive min_occupancy checks.
    auto scan_big_pad = rocke_gfx942_kda_chunk_scan_spec_default();
    scan_big_pad.tile.pad_dk = INT_MAX - 7;
    ok &= check(rocke_gfx942_kda_chunk_scan_spec_lds_bytes(&scan_big_pad) == -1,
                "scan lds_bytes detects overflow");
    ok &= check(
        !rocke_gfx942_kda_is_valid_scan_spec(&scan_big_pad, "gfx942", reason, sizeof(reason)),
        "scan huge pad_dk rejected");
    ok &= check_builder_refusal(b,
                                rocke_build_gfx942_kda_chunk_scan_new(&b, &scan_big_pad, "gfx942"),
                                "scan huge pad_dk build");

    auto scan_bad_occ = rocke_gfx942_kda_chunk_scan_spec_default();
    scan_bad_occ.min_occupancy = 0;
    ok &= check_reason(
        rocke_gfx942_kda_is_valid_scan_spec(&scan_bad_occ, "gfx942", reason, sizeof(reason)),
        reason,
        "min_occupancy (0) must be positive",
        "scan min_occupancy=0 rejected");
    scan_bad_occ.min_occupancy = -1;
    ok &= check_reason(
        rocke_gfx942_kda_is_valid_scan_spec(&scan_bad_occ, "gfx942", reason, sizeof(reason)),
        reason,
        "min_occupancy (-1) must be positive",
        "scan min_occupancy=-1 rejected");

    // 5. Negative / zero head_k in prep must never divide by zero or pass.
    auto prep_zero_dk = rocke_gfx942_kda_chunk_prep_spec_default();
    prep_zero_dk.head_k = 0;
    ok &= check_reason(
        rocke_gfx942_kda_is_valid_spec(&prep_zero_dk, "gfx942", reason, sizeof(reason)),
        reason,
        "block_size (256) must be a multiple of head_k (0), at least 2x, for the grouped "
        "cumulative sum",
        "prep head_k=0 rejected");
    prep_zero_dk.head_k = -16;
    ok &= check_reason(
        rocke_gfx942_kda_is_valid_spec(&prep_zero_dk, "gfx942", reason, sizeof(reason)),
        reason,
        "block_size (256) must be a multiple of head_k (-16), at least 2x, for the grouped "
        "cumulative sum",
        "prep head_k=-16 rejected");

    return ok;
}

bool test_oversized_kernel_name_handling()
{
    bool ok = true;
    const std::string huge_prefix(1200, 'k');
    char small_buf[8] = {'X', 'X', 'X', 'X', 'X', 'X', 'X', '\0'};
    char large_buf[2048] = {};
    rocke_ir_builder_t b;

    // Undersized output buffers must fail with ROCKE_ERR_VALUE (no silent truncation).
    auto prep = rocke_gfx942_kda_chunk_prep_spec_default();
    auto fused = rocke_gfx942_kda_chunk_fused_spec_default();
    auto scan = rocke_gfx942_kda_chunk_scan_spec_default();

    ok &= check(rocke_gfx942_kda_chunk_prep_spec_kernel_name(&prep, small_buf, sizeof(small_buf))
                        == ROCKE_ERR_VALUE
                    && small_buf[0] == '\0',
                "prep kernel_name rejects undersized buffer");
    ok &= check(rocke_gfx942_kda_chunk_fused_spec_kernel_name(&fused, small_buf, sizeof(small_buf))
                        == ROCKE_ERR_VALUE
                    && small_buf[0] == '\0',
                "fused kernel_name rejects undersized buffer");
    ok &= check(rocke_gfx942_kda_chunk_scan_spec_kernel_name(&scan, small_buf, sizeof(small_buf))
                        == ROCKE_ERR_VALUE
                    && small_buf[0] == '\0',
                "scan kernel_name rejects undersized buffer");
    ok &= check(rocke_gfx942_kda_chunk_prep_spec_kernel_name(&prep, nullptr, 128)
                    == ROCKE_ERR_VALUE,
                "prep kernel_name rejects null buffer");
    ok &= check(rocke_gfx942_kda_chunk_prep_spec_kernel_name(&prep, small_buf, 0)
                    == ROCKE_ERR_VALUE,
                "prep kernel_name rejects zero cap");

    // Oversized prefix exceeding the internal 1024-byte name buffer must fail cleanly in both
    // kernel_name() and build_*_new() (never truncate silently).
    prep.name = huge_prefix.c_str();
    fused.name = huge_prefix.c_str();
    scan.name = huge_prefix.c_str();

    ok &= check(rocke_gfx942_kda_chunk_prep_spec_kernel_name(&prep, large_buf, sizeof(large_buf))
                    == ROCKE_ERR_VALUE,
                "prep oversized name rejected");
    ok &= check(rocke_gfx942_kda_chunk_fused_spec_kernel_name(&fused, large_buf, sizeof(large_buf))
                    == ROCKE_ERR_VALUE,
                "fused oversized name rejected");
    ok &= check(rocke_gfx942_kda_chunk_scan_spec_kernel_name(&scan, large_buf, sizeof(large_buf))
                    == ROCKE_ERR_VALUE,
                "scan oversized name rejected");

    ok &= check_builder_refusal(
        b, rocke_build_gfx942_kda_chunk_prep_new(&b, &prep, "gfx942"), "prep oversized name build");
    ok &= check_builder_refusal(b,
                                rocke_build_gfx942_kda_chunk_fused_new(&b, &fused, "gfx942"),
                                "fused oversized name build");
    ok &= check_builder_refusal(
        b, rocke_build_gfx942_kda_chunk_scan_new(&b, &scan, "gfx942"), "scan oversized name build");

    return ok;
}

bool test_valid_smoke_and_host_helpers()
{
    bool ok = true;
    auto prep = rocke_gfx942_kda_chunk_prep_spec_default();
    auto fused = rocke_gfx942_kda_chunk_fused_spec_default();
    auto scan = rocke_gfx942_kda_chunk_scan_spec_default();

    char name_buf[256] = {};
    ok &= check(rocke_gfx942_kda_chunk_prep_spec_kernel_name(&prep, name_buf, sizeof(name_buf))
                        == ROCKE_OK
                    && name_buf[0] != '\0',
                "prep valid kernel_name");
    ok &= check(rocke_gfx942_kda_chunk_fused_spec_kernel_name(&fused, name_buf, sizeof(name_buf))
                        == ROCKE_OK
                    && name_buf[0] != '\0',
                "fused valid kernel_name");
    ok &= check(rocke_gfx942_kda_chunk_scan_spec_kernel_name(&scan, name_buf, sizeof(name_buf))
                        == ROCKE_OK
                    && name_buf[0] != '\0',
                "scan valid kernel_name");

    int grid[3] = {};
    ok &= check(rocke_gfx942_kda_chunk_prep_grid(&prep, 7, grid) && grid[0] == 7 && grid[1] == 1
                    && grid[2] == 1,
                "prep valid grid");
    ok &= check(rocke_gfx942_kda_chunk_fused_grid(&fused, 5, grid) && grid[0] == 5 && grid[1] == 1
                    && grid[2] == 1,
                "fused valid grid");
    ok &= check(rocke_gfx942_kda_chunk_scan_grid(&scan, 3, grid) && grid[0] == 3 && grid[1] == 1
                    && grid[2] == 1,
                "scan valid grid");

    const char** parts = nullptr;
    int n_parts = 0;
    ok &= check(rocke_gfx942_kda_tile_spec_name_parts(&prep.tile, &parts, &n_parts) && n_parts > 0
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
        rocke_build_gfx942_kda_chunk_prep_new(&b, &prep, "gfx942"), b, "prep valid build");
    ok &= build_and_serialize(
        rocke_build_gfx942_kda_chunk_fused_new(&b, &fused, "gfx942"), b, "fused valid build");
    ok &= build_and_serialize(
        rocke_build_gfx942_kda_chunk_scan_new(&b, &scan, "gfx942"), b, "scan valid build");

    return ok;
}

// own_out must publish *out only after every element exists: a getter that throws
// part-way leaves *out untouched (the caller has not set n_out either) and frees
// the array. Owned strings (own_str) already built are freed too (checked under
// ASan/LSan); borrowed elements are never freed.
bool test_own_out_owned_strings()
{
    bool ok = true;
    const std::vector<std::string> names = {"a", "bb", "ccc", "dddd"};

    const char** out = nullptr;
    int calls = 0;
    bool threw = false;
    try
    {
        py_adapt::own_out(names, &out, [&](const std::string& s) {
            if(++calls == 3)
                throw std::bad_alloc();
            return py_adapt::own_str(s);
        });
    }
    catch(const std::bad_alloc&)
    {
        threw = true;
    }
    ok &= check(threw, "own_out propagates the getter's exception");
    ok &= check(out == nullptr, "own_out leaves *out null when a getter throws");
    ok &= check(calls == 3, "own_out stops at the throwing element");

    out = nullptr;
    py_adapt::own_out(names, &out, [](const std::string& s) { return py_adapt::own_str(s); });
    ok &= check(out != nullptr, "own_out publishes *out on success");
    if(out != nullptr)
    {
        for(size_t i = 0; i < names.size(); ++i)
        {
            ok &= check(std::strcmp(out[i], names[i].c_str()) == 0, "own_out element value");
            std::free((void*)out[i]);
        }
        std::free(out);
    }
    return ok;
}

// Borrowed pointer elements (arena values, py::keep strings) must survive a throw:
// freeing them would be a double free (ASan reports it) and the reads below would
// hit freed memory.
bool test_own_out_borrowed_pointers()
{
    bool ok = true;
    int* cells[4];
    for(int i = 0; i < 4; ++i)
    {
        cells[i] = (int*)std::malloc(sizeof(int));
        *cells[i] = 100 + i;
    }
    const std::vector<int*> src(cells, cells + 4);

    int** out = nullptr;
    int calls = 0;
    bool threw = false;
    try
    {
        py_adapt::own_out(src, &out, [&](int* p) {
            if(++calls == 3)
                throw std::bad_alloc();
            return p;
        });
    }
    catch(const std::bad_alloc&)
    {
        threw = true;
    }
    ok &= check(threw, "own_out (borrowed) propagates the getter's exception");
    ok &= check(out == nullptr, "own_out (borrowed) leaves *out null when a getter throws");
    for(int i = 0; i < 4; ++i)
    {
        ok &= check(*cells[i] == 100 + i, "borrowed element untouched after a throw");
        std::free(cells[i]);
    }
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
    ok &= test_own_out_owned_strings();
    ok &= test_own_out_borrowed_pointers();
    if(!ok)
        return 1;
    std::puts("test_gfx942_kda_chunkwise_safety: PASS");
    return 0;
}
