// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * Host-only safety test of the batched contraction C++ twin
 * (cpp/instances/common/batched_contraction.cpp): every extern "C" entry it
 * exports must refuse a NULL argument, a spec the Python would refuse and an
 * undersized output buffer without crashing and without letting a C++
 * exception cross the C boundary, and must report an allocation failure as a
 * failure (never as a half-built result).
 *
 * Allocation failure is injected by failing the Nth allocation of the call
 * (malloc on glibc, which also covers std::string / std::vector through
 * operator new and the builder's arena; operator new elsewhere), for N = 1, 2,
 * ... until the call completes without reaching the Nth allocation.
 */
#include "rocke/instance_batched_contraction.h"
#include "rocke/instance_gemm_universal.h"
#include "rocke/ir_serialize.h"

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <string_view>

// Failures are injected at malloc where the C library lets a program replace it
// (glibc, not under a sanitizer); elsewhere at operator new, which sees only the
// C++ allocations (an entry that allocates in C alone then has no failure point).
#if defined(__GLIBC__) && !defined(__SANITIZE_ADDRESS__) && !defined(ROCKE_SAFETY_ASAN)
constexpr bool kMallocHook = true;
#else
constexpr bool kMallocHook = false;
#endif

// ---- allocation failure injection ------------------------------------------

namespace
{
// Fail the Nth allocation while armed (0 = disarmed). One shot: it disarms when
// it fires, so the error path that follows can allocate.
long g_fail_nth = 0;
bool g_fired = false;

bool inject_failure()
{
    if(g_fail_nth == 0)
        return false;
    if(--g_fail_nth > 0)
        return false;
    g_fired = true;
    return true;
}

void arm(long nth)
{
    g_fail_nth = nth;
    g_fired = false;
}

void disarm()
{
    g_fail_nth = 0;
}
} // namespace

// Outstanding C allocations: the malloc hook below counts them (glibc, no
// sanitizer), so the failure sweeps also prove that no allocation failure leaks.
// Under AddressSanitizer the leak detector does that job (rocke_<kernel>_safety_asan).
static long g_live_allocs = 0;

#if defined(__GLIBC__) && !defined(__SANITIZE_ADDRESS__) && !defined(ROCKE_SAFETY_ASAN)
extern "C" {
void* __libc_malloc(size_t);
void* __libc_calloc(size_t, size_t);
void* __libc_realloc(void*, size_t);
void __libc_free(void*);

void* malloc(size_t n)
{
    if(inject_failure())
        return nullptr;
    void* r = __libc_malloc(n);
    if(r != nullptr)
        ++g_live_allocs;
    return r;
}
void* calloc(size_t a, size_t b)
{
    if(inject_failure())
        return nullptr;
    void* r = __libc_calloc(a, b);
    if(r != nullptr)
        ++g_live_allocs;
    return r;
}
void* realloc(void* p, size_t n)
{
    if(inject_failure())
        return nullptr;
    void* r = __libc_realloc(p, n);
    if(p == nullptr && r != nullptr)
        ++g_live_allocs;
    else if(p != nullptr && n == 0)
        --g_live_allocs;
    return r;
}
void free(void* p)
{
    if(p != nullptr)
        --g_live_allocs;
    __libc_free(p);
}
}
#else
void* operator new(size_t n)
{
    if(inject_failure())
        throw std::bad_alloc();
    if(void* p = std::malloc(n ? n : 1))
        return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept
{
    std::free(p);
}
void operator delete(void* p, size_t) noexcept
{
    std::free(p);
}
#endif

namespace
{

bool check(bool cond, const char* msg)
{
    if(!cond)
        std::fprintf(stderr, "FAIL: %s\n", msg);
    return cond;
}

bool contains(const char* haystack, const char* needle)
{
    return std::string_view(haystack).find(needle) != std::string_view::npos;
}

// A refusal: no kernel, a sticky error with text; the builder is then freed.
bool check_builder_refusal(rocke_ir_builder_t& b,
                           rocke_kernel_def_t* k,
                           const char* label,
                           const char* expected_text = nullptr)
{
    const char* err = rocke_ir_builder_error(&b);
    bool ok = (k == nullptr) && !rocke_ir_builder_ok(&b) && err != nullptr && err[0] != '\0';
    if(ok && expected_text != nullptr)
        ok = contains(err, expected_text);
    if(!ok)
    {
        std::fprintf(stderr,
                     "FAIL [%s]: expected refusal, got k=%p ok=%d err='%s'\n",
                     label,
                     static_cast<void*>(k),
                     int(rocke_ir_builder_ok(&b)),
                     err ? err : "");
    }
    rocke_ir_builder_free(&b);
    return ok;
}

bool build_ok(rocke_ir_builder_t& b, rocke_kernel_def_t* k, const char* label)
{
    char* text = nullptr;
    const bool ok = k != nullptr && rocke_ir_builder_ok(&b)
                    && rocke_ir_serialize(k, &text) == ROCKE_OK && text != nullptr;
    if(!ok)
        std::fprintf(stderr,
                     "FAIL [%s]: valid build did not produce a kernel (%s)\n",
                     label,
                     rocke_ir_builder_error(&b));
    std::free(text);
    rocke_ir_builder_free(&b);
    return ok;
}

constexpr const char* kUnknownArchHead = "unknown gfx target 'gfx000'";
constexpr const char* kDefaultName
    = "rocke_batched_contraction_b2x3_fp16_t64x64x32_w2x2x1_wt32x32x16_compv4_intrawave_cshuffle_"
      "bat";

// The spec of the parity corpus's first config: 64x64x32 tile, 2x2 warps, batch
// shape (2, 3). The caller frees it with rocke_batched_contraction_spec_free.
rocke_batched_contraction_spec_t make_spec()
{
    rocke_batched_contraction_spec_t s = rocke_batched_contraction_spec_default();
    s.tile.tile_m = 64;
    s.tile.tile_n = 64;
    s.tile.tile_k = 32;
    s.tile.warp_m = 2;
    s.tile.warp_n = 2;
    s.tile.warp_tile_m = 32;
    s.tile.warp_tile_n = 32;
    s.tile.warp_tile_k = 16;
    s.batch_shape = static_cast<int*>(std::malloc(2 * sizeof(int)));
    s.batch_shape[0] = 2;
    s.batch_shape[1] = 3;
    s.n_batch_shape = 2;
    s.cap_batch_shape = 2;
    rocke_batched_contraction_spec_validate(&s);
    return s;
}

// A spec with the given batch dims (borrowed: not freed through the struct).
rocke_batched_contraction_spec_t with_shape(rocke_batched_contraction_spec_t s, int* dims, int n)
{
    s.batch_shape = dims;
    s.n_batch_shape = n;
    s.cap_batch_shape = n;
    return s;
}

bool test_defaults()
{
    bool ok = true;
    auto s = rocke_batched_contraction_spec_default();
    ok &= check(s.name != nullptr && std::strcmp(s.name, "rocke_batched_contraction") == 0,
                "default name");
    ok &= check(s.wave_size == 64 && s.block_size == 0, "default wave_size, block_size");
    ok &= check(s.batch_shape == nullptr && s.n_batch_shape == 0 && s.cap_batch_shape == 0,
                "default batch shape is empty");
    ok &= check(s.trait.pipeline != nullptr && std::strcmp(s.trait.pipeline, "compv4") == 0
                    && std::strcmp(s.trait.scheduler, "intrawave") == 0
                    && std::strcmp(s.trait.epilogue, "cshuffle") == 0,
                "default trait is the TraitSpec() default");
    ok &= check(s.tile.warp_k == 1 && s.tile.warp_tile_m == 32 && s.tile.warp_tile_k == 16,
                "default tile carries the TileSpec() defaults");
    rocke_batched_contraction_spec_free(&s);
    ok &= check(s.batch_shape == nullptr && s.n_batch_shape == 0,
                "free leaves an empty list behind");
    rocke_batched_contraction_spec_free(&s); // freeing twice is harmless
    auto v = make_spec();
    ok &= check(v.block_size == 256, "validate derives block_size (warp_m*warp_n*warp_k*wave)");
    char reason[256] = {};
    ok &= check(rocke_batched_contraction_is_valid_spec(&v, "gfx950", reason, sizeof(reason))
                    && std::strcmp(reason, "ok") == 0,
                "the corpus spec validates");
    rocke_batched_contraction_spec_free(&v);
    return ok;
}

bool test_null_arguments()
{
    bool ok = true;
    auto spec = make_spec();
    char reason[256] = {};
    char name[256] = {};
    int grid[3] = {};

    // free / validate: a NULL spec is a no-op.
    rocke_batched_contraction_spec_free(nullptr);
    rocke_batched_contraction_spec_validate(nullptr);

    // batch_count.
    ok &= check(rocke_batched_contraction_spec_batch_count(nullptr, reason, sizeof(reason)) == -1
                    && std::strcmp(reason, "NULL spec") == 0,
                "batch_count NULL spec");
    ok &= check(rocke_batched_contraction_spec_batch_count(nullptr, nullptr, 0) == -1,
                "batch_count NULL spec, NULL reason");
    ok &= check(rocke_batched_contraction_spec_batch_count(&spec, nullptr, 0) == 6,
                "batch_count of (2, 3), NULL reason");

    // to_batched_spec: the zeroed value for a NULL spec.
    const rocke_batched_gemm_spec_t zero = rocke_batched_contraction_spec_to_batched_spec(nullptr);
    ok &= check(zero.name == nullptr && zero.batch_size == 0 && zero.block_size == 0,
                "to_batched_spec NULL spec is zeroed");
    const rocke_batched_gemm_spec_t bg = rocke_batched_contraction_spec_to_batched_spec(&spec);
    ok &= check(bg.name != nullptr && std::strcmp(bg.name, "rocke_batched_contraction_b2x3") == 0
                    && bg.batch_size == 6 && bg.block_size == 256,
                "to_batched_spec carries the name tag, the batch count and the block size");

    // kernel_name.
    ok &= check(rocke_batched_contraction_spec_kernel_name(nullptr, name, sizeof(name)) != ROCKE_OK,
                "kernel_name NULL spec");
    ok &= check(rocke_batched_contraction_spec_kernel_name(&spec, nullptr, 0) != ROCKE_OK,
                "kernel_name NULL out");
    ok &= check(rocke_batched_contraction_spec_kernel_name(&spec, name, sizeof(name)) == ROCKE_OK
                    && std::strcmp(name, kDefaultName) == 0,
                "kernel_name of the corpus spec");
    auto null_name = spec;
    null_name.name = nullptr; // Python's None: formatted as "None"
    ok &= check(rocke_batched_contraction_spec_kernel_name(&null_name, name, sizeof(name))
                        == ROCKE_OK
                    && std::strncmp(name, "None_b2x3_", 10) == 0,
                "kernel_name NULL name is None");

    // is_valid_spec: NULL spec, NULL reason, NULL arch (gfx950).
    ok &= check(!rocke_batched_contraction_is_valid_spec(nullptr, "gfx950", reason, sizeof(reason))
                    && std::strcmp(reason, "NULL spec") == 0,
                "validate NULL spec refused with a reason");
    ok &= check(!rocke_batched_contraction_is_valid_spec(nullptr, nullptr, nullptr, 0),
                "validate NULL spec and NULL reason");
    ok &= check(rocke_batched_contraction_is_valid_spec(&spec, nullptr, nullptr, 0),
                "validate NULL arch (gfx950) and NULL reason");
    ok &= check(rocke_batched_contraction_is_valid_spec(&spec, nullptr, reason, sizeof(reason))
                    && std::strcmp(reason, "ok") == 0,
                "validate NULL arch");
    ok &= check(
        rocke_batched_contraction_is_valid_spec(&null_name, "gfx950", reason, sizeof(reason)),
        "validate NULL name (Python None) accepted");
    reason[0] = '\0';
    ok &= check(!rocke_batched_contraction_is_valid_spec(&spec, "gfx000", reason, 4)
                    && std::strlen(reason) == 3,
                "validate cuts a reason to the buffer and terminates it");

    // grid: NULL spec, NULL out, NULL reason.
    ok &= check(!rocke_batched_contraction_grid(nullptr, 100, 200, grid, reason, sizeof(reason))
                    && std::strcmp(reason, "NULL spec") == 0,
                "grid NULL spec");
    ok &= check(!rocke_batched_contraction_grid(&spec, 100, 200, nullptr, reason, sizeof(reason))
                    && std::strcmp(reason, "NULL out") == 0,
                "grid NULL out");
    ok &= check(!rocke_batched_contraction_grid(nullptr, 100, 200, nullptr, nullptr, 0),
                "grid NULL spec, out and reason");
    ok &= check(rocke_batched_contraction_grid(&spec, 100, 200, grid, nullptr, 0) && grid[0] == 4
                    && grid[1] == 2 && grid[2] == 6,
                "grid (N tiles, M tiles, batch count), NULL reason");

    // flatten_batch_strides: NULL list with a count, and with none.
    ok &= check(rocke_batched_contraction_flatten_batch_strides(nullptr, 2, 7) == -1,
                "flatten_batch_strides NULL list with a count");
    ok &= check(rocke_batched_contraction_flatten_batch_strides(nullptr, 0, 7) == 7,
                "flatten_batch_strides empty batch");

    // build: NULL builder, NULL spec (the builder is initialised and freeable).
    ok &= check(rocke_build_batched_contraction_new(nullptr, &spec, "gfx950") == nullptr,
                "build NULL builder");
    ok &= check(rocke_build_batched_contraction_new(nullptr, nullptr, nullptr) == nullptr,
                "build NULL builder and spec");
    rocke_ir_builder_t b;
    std::memset(&b, 0x5a, sizeof(b)); // garbage: the entry must initialise it
    ok &= check_builder_refusal(b,
                                rocke_build_batched_contraction_new(&b, nullptr, "gfx950"),
                                "build NULL spec",
                                "NULL spec");
    // NULL arch is the Python default (gfx950); NULL name is None.
    ok &= build_ok(b, rocke_build_batched_contraction_new(&b, &spec, nullptr), "build NULL arch");
    ok &= build_ok(
        b, rocke_build_batched_contraction_new(&b, &null_name, "gfx950"), "build NULL name");

    rocke_batched_contraction_spec_free(&spec);
    return ok;
}

bool test_values_and_refusals()
{
    bool ok = true;
    auto spec = make_spec();
    char reason[2048] = {};
    char name[512] = {};
    int grid[3] = {};
    rocke_ir_builder_t b;

    // Batch shapes: the flattened count and the kernel-name tag.
    int none_dims[1] = {0};
    auto empty = with_shape(spec, none_dims, 0);
    ok &= check(rocke_batched_contraction_spec_batch_count(&empty, nullptr, 0) == 1,
                "batch_count of an empty shape is 1");
    ok &= check(rocke_batched_contraction_spec_kernel_name(&empty, name, sizeof(name)) == ROCKE_OK
                    && std::strncmp(name, "rocke_batched_contraction_bscalar_", 34) == 0,
                "kernel_name of an empty shape says bscalar");
    int dims4[4] = {1, 1, 1, 1};
    auto rank4 = with_shape(spec, dims4, 4);
    ok &= build_ok(b, rocke_build_batched_contraction_new(&b, &rank4, "gfx950"), "rank-4 batch");

    // flatten_batch_strides: Python's early returns.
    const int pos[2] = {2, 3};
    const int zero_dim[2] = {2, 0};
    const int neg_dim[2] = {2, -1};
    ok &= check(rocke_batched_contraction_flatten_batch_strides(pos, 2, 7) == 7, "strides (2, 3)");
    ok &= check(rocke_batched_contraction_flatten_batch_strides(zero_dim, 2, 7) == 0,
                "strides with a zero dim");
    ok &= check(rocke_batched_contraction_flatten_batch_strides(neg_dim, 2, 7) == 0,
                "strides with a negative dim");

    // The refusals, in Python's order and wording.
    int bad_dims[2] = {0, 3};
    auto bad = with_shape(spec, bad_dims, 2);
    ok &= check(!rocke_batched_contraction_is_valid_spec(&bad, "gfx950", reason, sizeof(reason))
                    && std::strcmp(reason, "batch_shape must be all positive, got [0, 3]") == 0,
                "zero batch dim refused");
    ok &= check_builder_refusal(
        b,
        rocke_build_batched_contraction_new(&b, &bad, "gfx950"),
        "build zero batch dim",
        "invalid batched_contraction spec for gfx950: batch_shape must be all positive");
    int neg_dims[2] = {2, -3};
    bad = with_shape(spec, neg_dims, 2);
    ok &= check(!rocke_batched_contraction_is_valid_spec(&bad, "gfx950", reason, sizeof(reason))
                    && std::strcmp(reason, "batch_shape must be all positive, got [2, -3]") == 0,
                "negative batch dim refused");
    ok &= check(
        !rocke_batched_contraction_is_valid_spec(&spec, "gfx942", reason, sizeof(reason))
            && contains(reason, "base batched_gemm spec invalid: unsupported fp16 warp_tile"),
        "the 32x32x16 atom is refused on gfx942");
    auto s = spec;
    s.wave_size = 32;
    ok &= check(!rocke_batched_contraction_is_valid_spec(&s, "gfx950", reason, sizeof(reason))
                    && std::strcmp(reason,
                                   "base batched_gemm spec invalid: spec wave_size 32 != gfx950 "
                                   "wave_size 64")
                           == 0,
                "wave_size mismatch refused");
    s = spec;
    s.block_size = 999;
    ok &= check(!rocke_batched_contraction_is_valid_spec(&s, "gfx950", reason, sizeof(reason))
                    && contains(reason, "block_size 999 != warp_m*warp_n*wave_size = 256"),
                "block_size override refused");
    s = spec;
    s.trait.dtl_prefetch = true;
    ok &= check_builder_refusal(b,
                                rocke_build_batched_contraction_new(&b, &s, "gfx950"),
                                "dtl_prefetch without direct_to_lds",
                                "dtl_prefetch requires direct_to_lds=True");
    s = spec;
    s.trait.direct_to_lds = true;
    s.tile.tile_k = 4;
    s.tile.warp_tile_k = 4;
    ok &= check(!rocke_build_batched_contraction_new(&b, &s, "gfx950") && !rocke_ir_builder_ok(&b)
                    && rocke_ir_builder_error(&b)[0] != '\0',
                "a refused direct_to_lds build reports a reason");
    rocke_ir_builder_free(&b);

    // The unknown-arch reason fits a caller buffer (longer than the builder's
    // 256-byte error record), whole, for any arch length.
    ok &= check(!rocke_batched_contraction_is_valid_spec(&spec, "gfx000", reason, sizeof(reason))
                    && std::strlen(reason) > 255 && contains(reason, kUnknownArchHead),
                "unknown arch reason carried whole");
    const std::string long_arch(3000, 'g');
    static char big_reason[16384];
    ok &= check(!rocke_batched_contraction_is_valid_spec(
                    &spec, long_arch.c_str(), big_reason, sizeof(big_reason))
                    && std::strlen(big_reason) > 3000 && contains(big_reason, long_arch.c_str()),
                "a 3000-character arch reason is carried whole");

    // A batch count past a C int: batch_size saturates, the count and the grid
    // refuse (the C int cannot carry it), nothing wraps.
    int huge_dims[2] = {1 << 20, 1 << 20};
    auto huge = with_shape(spec, huge_dims, 2);
    ok &= check(rocke_batched_contraction_spec_batch_count(&huge, reason, sizeof(reason)) == -1
                    && std::strcmp(reason, "result does not fit in C int") == 0,
                "batch_count past a C int refused");
    ok &= check(rocke_batched_contraction_spec_to_batched_spec(&huge).batch_size == INT_MAX,
                "to_batched_spec saturates batch_size");
    ok &= check(!rocke_batched_contraction_grid(&huge, 100, 200, grid, reason, sizeof(reason))
                    && std::strcmp(reason, "result does not fit in C int") == 0,
                "grid past a C int refused");
    ok &= build_ok(
        b, rocke_build_batched_contraction_new(&b, &huge, "gfx950"), "huge batch builds");

    // Output buffers: undersized fails with ROCKE_ERR_VALUE, never truncates.
    char tiny[8];
    std::memset(tiny, 'x', sizeof(tiny));
    ok &= check(rocke_batched_contraction_spec_kernel_name(&spec, tiny, sizeof(tiny))
                        == ROCKE_ERR_VALUE
                    && tiny[0] == '\0',
                "kernel_name undersized buffer");
    ok &= check(rocke_batched_contraction_spec_kernel_name(&spec, tiny, 0) == ROCKE_ERR_VALUE,
                "kernel_name empty buffer");
    char exact[256];
    const size_t n = std::strlen(kDefaultName);
    ok &= check(rocke_batched_contraction_spec_kernel_name(&spec, exact, n + 1) == ROCKE_OK,
                "kernel_name exact fit");
    ok &= check(rocke_batched_contraction_spec_kernel_name(&spec, exact, n) == ROCKE_ERR_VALUE,
                "kernel_name one byte short");

    // Names and trait strings have no length limit: kernel_name and the build
    // carry them whole.
    const std::string huge_name(5000, 'n');
    s = spec;
    s.name = huge_name.c_str();
    static char big[16384];
    ok &= check(rocke_batched_contraction_spec_kernel_name(&s, big, sizeof(big)) == ROCKE_OK
                    && std::strlen(big)
                           == 5000 + std::strlen(kDefaultName)
                                  - std::strlen("rocke_batched_contraction"),
                "kernel_name long prefix");
    ok &= build_ok(b, rocke_build_batched_contraction_new(&b, &s, "gfx950"), "long name build");
    const std::string long_pipe(5000, 'p');
    s = spec;
    s.trait.pipeline = long_pipe.c_str();
    ok &= check(rocke_batched_contraction_spec_kernel_name(&s, big, sizeof(big)) == ROCKE_OK
                    && contains(big, long_pipe.c_str()) && big[std::strlen(big) - 1] == 't',
                "kernel_name long pipeline whole");
    ok &= build_ok(b, rocke_build_batched_contraction_new(&b, &s, "gfx950"), "long pipeline build");

    // The valid builds: every pipeline / epilogue / scheduler, both archs.
    for(const char* pipe : {"mem", "compv3", "compv4", "wsp3"})
    {
        for(const char* epi : {"default", "cshuffle"})
        {
            s = spec;
            s.trait.pipeline = pipe;
            s.trait.epilogue = epi;
            ok &= build_ok(b, rocke_build_batched_contraction_new(&b, &s, "gfx950"), "valid");
        }
    }
    s = spec;
    s.tile.warp_tile_k = 8;
    ok &= build_ok(b, rocke_build_batched_contraction_new(&b, &s, "gfx942"), "valid gfx942");

    rocke_batched_contraction_spec_free(&spec);
    return ok;
}

// Fail the Nth allocation of `call` for N = 1, 2, ... until a call completes
// with the injection unfired. `call` runs the entry under test and must disarm
// (the harness's own allocations are not the subject) as soon as it returns.
// `check_failed` examines the result of a call the injection hit; `check_ok`
// that of one it did not. `expect_allocation` is false for an entry that may
// allocate nothing.
template <typename Call, typename CheckFailed, typename CheckOk>
bool sweep_allocation_failures(const char* label,
                               bool expect_allocation,
                               Call call,
                               CheckFailed check_failed,
                               CheckOk check_ok)
{
    for(long nth = 1; nth < 100000; ++nth)
    {
        arm(nth);
        auto result = call();
        disarm();
        if(!g_fired)
        {
            bool ok = check_ok(result);
            if(kMallocHook && expect_allocation && nth < 2)
                ok &= check(false, "no allocation seen: the sweep proved nothing");
            std::fprintf(stderr, "ok   [%s]: %ld allocation points survived\n", label, nth - 1);
            return ok;
        }
        if(!check_failed(result))
        {
            std::fprintf(
                stderr, "FAIL [%s]: allocation #%ld failed and was not reported\n", label, nth);
            return false;
        }
    }
    return check(false, "allocation sweep did not terminate");
}

// The builder under test lives here, not in a result the sweep copies: a
// builder points into itself once it is initialised.
rocke_ir_builder_t g_builder;

rocke_kernel_def_t* build_for_sweep(const rocke_batched_contraction_spec_t& spec, const char* arch)
{
    std::memset(&g_builder, 0, sizeof(g_builder));
    rocke_kernel_def_t* k = rocke_build_batched_contraction_new(&g_builder, &spec, arch);
    disarm();
    return k;
}

bool test_allocation_failures()
{
    bool ok = true;
    auto spec = make_spec();

    // build: a failed allocation is a refusal (NULL kernel, sticky error), and
    // the builder is still freeable. A build the injection did not hit is whole.
    ok &= sweep_allocation_failures(
        "build",
        true,
        [&]() { return build_for_sweep(spec, "gfx950"); },
        [&](rocke_kernel_def_t* k) {
            const bool reported = k == nullptr && !rocke_ir_builder_ok(&g_builder);
            if(!reported)
                std::fprintf(stderr,
                             "  build under a failed allocation: k=%p ok=%d err='%s'\n",
                             static_cast<void*>(k),
                             int(rocke_ir_builder_ok(&g_builder)),
                             rocke_ir_builder_error(&g_builder));
            rocke_ir_builder_free(&g_builder);
            return reported;
        },
        [&](rocke_kernel_def_t* k) {
            const bool whole = k != nullptr && rocke_ir_builder_ok(&g_builder);
            rocke_ir_builder_free(&g_builder);
            return check(whole, "build without a failed allocation succeeds");
        });

    // The same under a refusal that formats a long message.
    ok &= sweep_allocation_failures(
        "build refusal (unknown arch)",
        true,
        [&]() { return build_for_sweep(spec, "gfx000"); },
        [&](rocke_kernel_def_t* k) {
            const bool reported = k == nullptr && !rocke_ir_builder_ok(&g_builder);
            rocke_ir_builder_free(&g_builder);
            return reported;
        },
        [&](rocke_kernel_def_t* k) {
            const bool refused = k == nullptr && !rocke_ir_builder_ok(&g_builder);
            rocke_ir_builder_free(&g_builder);
            return check(refused, "unknown arch still refused");
        });

    // kernel_name: OK with the text, or a failure status and a terminated,
    // empty buffer.
    static char name_out[256];
    ok &= sweep_allocation_failures(
        "kernel_name",
        true,
        [&]() {
            std::memset(name_out, 'x', sizeof(name_out));
            const rocke_status_t st
                = rocke_batched_contraction_spec_kernel_name(&spec, name_out, sizeof(name_out));
            disarm();
            return st;
        },
        [&](rocke_status_t st) { return st != ROCKE_OK && name_out[0] == '\0'; },
        [&](rocke_status_t st) {
            return check(st == ROCKE_OK && std::strcmp(name_out, kDefaultName) == 0,
                         "kernel_name without a failed allocation");
        });

    // is_valid_spec: false with a non-empty reason on a refusal; on an accept,
    // false with a reason when an allocation fails.
    static char reason[1024];
    ok &= sweep_allocation_failures(
        "is_valid_spec accept",
        true,
        [&]() {
            reason[0] = '\0';
            const bool v
                = rocke_batched_contraction_is_valid_spec(&spec, "gfx950", reason, sizeof(reason));
            disarm();
            return v;
        },
        [&](bool v) { return !v && reason[0] != '\0'; },
        [&](bool v) { return check(v && std::strcmp(reason, "ok") == 0, "validate accept"); });
    int bad_dims[2] = {0, 3};
    auto bad = with_shape(spec, bad_dims, 2);
    ok &= sweep_allocation_failures(
        "is_valid_spec refusal",
        true,
        [&]() {
            reason[0] = '\0';
            const bool v
                = rocke_batched_contraction_is_valid_spec(&bad, "gfx950", reason, sizeof(reason));
            disarm();
            return v;
        },
        [&](bool v) { return !v && reason[0] != '\0'; },
        [&](bool v) {
            return check(
                !v && std::strcmp(reason, "batch_shape must be all positive, got [0, 3]") == 0,
                "validate refusal text");
        });
    ok &= sweep_allocation_failures(
        "is_valid_spec unknown arch",
        false,
        [&]() {
            reason[0] = '\0';
            const bool v
                = rocke_batched_contraction_is_valid_spec(&spec, "gfx000", reason, sizeof(reason));
            disarm();
            return v;
        },
        [&](bool v) { return !v && reason[0] != '\0'; },
        [&](bool v) { return check(!v && std::strlen(reason) > 255, "arch refusal text whole"); });

    // batch_count and grid: the value, or a failure with a reason.
    ok &= sweep_allocation_failures(
        "batch_count",
        false,
        [&]() {
            reason[0] = '\0';
            const int n = rocke_batched_contraction_spec_batch_count(&spec, reason, sizeof(reason));
            disarm();
            return n;
        },
        [&](int n) { return n == -1 && reason[0] != '\0'; },
        [&](int n) { return check(n == 6, "batch_count without a failed allocation"); });
    static int grid_out[3];
    ok &= sweep_allocation_failures(
        "grid",
        true,
        [&]() {
            reason[0] = '\0';
            const bool v
                = rocke_batched_contraction_grid(&spec, 100, 200, grid_out, reason, sizeof(reason));
            disarm();
            return v;
        },
        [&](bool v) { return !v && reason[0] != '\0'; },
        [&](bool v) {
            return check(v && grid_out[0] == 4 && grid_out[1] == 2 && grid_out[2] == 6,
                         "grid without a failed allocation");
        });

    // to_batched_spec and flatten_batch_strides: the value, or the zeroed / -1
    // failure value; never a crash.
    ok &= sweep_allocation_failures(
        "to_batched_spec",
        true,
        [&]() {
            const rocke_batched_gemm_spec_t g
                = rocke_batched_contraction_spec_to_batched_spec(&spec);
            disarm();
            return g;
        },
        [&](const rocke_batched_gemm_spec_t& g) { return g.name == nullptr && g.batch_size == 0; },
        [&](const rocke_batched_gemm_spec_t& g) {
            return check(g.name != nullptr && g.batch_size == 6, "to_batched_spec whole");
        });
    const int dims[2] = {2, 3};
    ok &= sweep_allocation_failures(
        "flatten_batch_strides",
        false,
        [&]() {
            const int v = rocke_batched_contraction_flatten_batch_strides(dims, 2, 7);
            disarm();
            return v;
        },
        [&](int v) { return v == -1; },
        [&](int v) { return check(v == 7, "flatten_batch_strides whole"); });

    rocke_batched_contraction_spec_free(&spec);
    return ok;
}

} // namespace

static bool no_leak_since(long before)
{
#if defined(__GLIBC__) && !defined(__SANITIZE_ADDRESS__) && !defined(ROCKE_SAFETY_ASAN)
    if(g_live_allocs != before)
    {
        std::fprintf(
            stderr,
            "FAIL: %ld allocation(s) outstanding after the sweeps (leak on a failed path)\n",
            g_live_allocs - before);
        return false;
    }
#else
    (void)before;
#endif
    return true;
}

int main()
{
    bool ok = true;
    // Every test runs twice: the first pass makes the allocations that live for the
    // whole process (stdio buffers, interned strings), so the second must leave the
    // outstanding count where the first left it.
    const auto run_all = [&]() {
        ok &= test_defaults();
        ok &= test_null_arguments();
        ok &= test_values_and_refusals();
        ok &= test_allocation_failures();
    };
    run_all();
    const long live_before = g_live_allocs;
    run_all();
    ok &= no_leak_since(live_before);
    if(ok)
        std::printf("rocke_batched_contraction_safety: ok\n");
    return ok ? 0 : 1;
}
