// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * Host-only safety test of the batched 2D transpose C++ twin
 * (cpp/instances/common/batched_transpose.cpp): every extern "C" entry it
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
#include "rocke/instance_batched_transpose.h"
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
#define ROCKE_SAFETY_MALLOC_HOOK 1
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
        std::fprintf(stderr, "FAIL [%s]: valid build did not produce a kernel\n", label);
    std::free(text);
    rocke_ir_builder_free(&b);
    return ok;
}

constexpr const char* kUnknownArchHead = "unknown gfx target 'gfx000'";
constexpr const char* kDefaultName = "rocke_batched_transpose2d_f16_64x64_v8_p8";

bool test_defaults()
{
    bool ok = true;
    const auto s = rocke_batched_transpose2d_spec_default();
    ok &= check(s.tile_m == 64 && s.tile_n == 64 && s.vec == 8 && s.lds_pad == 8, "default ints");
    ok &= check(s.dtype != nullptr && std::strcmp(s.dtype, "f16") == 0, "default dtype");
    ok &= check(s.name != nullptr && std::strcmp(s.name, "rocke_batched_transpose2d") == 0,
                "default name");
    ok &= check(rocke_batched_transpose2d_block_size(&s) == 512, "default block size");
    char reason[256] = {};
    ok &= check(rocke_batched_transpose2d_is_valid_spec(&s, "gfx950", reason, sizeof(reason))
                    && std::strcmp(reason, "ok") == 0,
                "default spec validates");
    return ok;
}

bool test_null_arguments()
{
    bool ok = true;
    const auto spec = rocke_batched_transpose2d_spec_default();
    char reason[256] = {};
    char name[256] = {};

    // block_size.
    ok &= check(rocke_batched_transpose2d_block_size(nullptr) == 0, "block_size NULL spec");

    // kernel_name.
    ok &= check(rocke_batched_transpose2d_kernel_name(nullptr, name, sizeof(name)) != ROCKE_OK,
                "kernel_name NULL spec");
    ok &= check(rocke_batched_transpose2d_kernel_name(&spec, nullptr, 0) != ROCKE_OK,
                "kernel_name NULL out");
    ok &= check(rocke_batched_transpose2d_kernel_name(&spec, name, sizeof(name)) == ROCKE_OK
                    && std::strcmp(name, kDefaultName) == 0,
                "kernel_name default");
    // NULL name (Python's None) and NULL dtype are dropped, as Python's join
    // drops a falsy part.
    auto null_name = spec;
    null_name.name = nullptr;
    ok &= check(rocke_batched_transpose2d_kernel_name(&null_name, name, sizeof(name)) == ROCKE_OK
                    && std::strcmp(name, "f16_64x64_v8_p8") == 0,
                "kernel_name NULL name drops the prefix");
    auto null_dtype = spec;
    null_dtype.dtype = nullptr;
    ok &= check(rocke_batched_transpose2d_kernel_name(&null_dtype, name, sizeof(name)) == ROCKE_OK
                    && std::strcmp(name, "rocke_batched_transpose2d_64x64_v8_p8") == 0,
                "kernel_name NULL dtype drops the part");
    auto slash = spec;
    slash.name = "a/b";
    ok &= check(rocke_batched_transpose2d_kernel_name(&slash, name, sizeof(name)) == ROCKE_OK
                    && std::strcmp(name, "a_b_f16_64x64_v8_p8") == 0,
                "kernel_name replaces '/'");

    // is_valid_spec: NULL spec, NULL reason, NULL arch (gfx950), NULL dtype.
    ok &= check(!rocke_batched_transpose2d_is_valid_spec(nullptr, "gfx950", reason, sizeof(reason))
                    && reason[0] != '\0',
                "validate NULL spec refused with a reason");
    ok &= check(!rocke_batched_transpose2d_is_valid_spec(nullptr, nullptr, nullptr, 0),
                "validate NULL spec and NULL reason");
    ok &= check(rocke_batched_transpose2d_is_valid_spec(&spec, nullptr, nullptr, 0),
                "validate NULL arch (gfx950) and NULL reason");
    ok &= check(rocke_batched_transpose2d_is_valid_spec(&spec, nullptr, reason, sizeof(reason))
                    && std::strcmp(reason, "ok") == 0,
                "validate NULL arch");
    ok &= check(
        !rocke_batched_transpose2d_is_valid_spec(&null_dtype, "gfx950", reason, sizeof(reason))
            && std::strcmp(reason, "unsupported dtype None") == 0,
        "validate NULL dtype is Python's None");
    auto bad = spec;
    bad.dtype = "f32";
    reason[0] = '\0';
    ok &= check(!rocke_batched_transpose2d_is_valid_spec(&bad, "gfx950", reason, 4)
                    && std::strlen(reason) == 3,
                "validate cuts a reason to the buffer and terminates it");
    ok &= check(
        rocke_batched_transpose2d_is_valid_spec(&null_name, "gfx950", reason, sizeof(reason)),
        "validate NULL name (Python None) accepted");

    // build: NULL builder, NULL spec (the builder is initialised and freeable).
    ok &= check(rocke_build_batched_transpose2d_new(nullptr, &spec, "gfx950") == nullptr,
                "build NULL builder");
    ok &= check(rocke_build_batched_transpose2d_new(nullptr, nullptr, nullptr) == nullptr,
                "build NULL builder and spec");
    rocke_ir_builder_t b;
    std::memset(&b, 0x5a, sizeof(b)); // garbage: the entry must initialise it
    ok &= check_builder_refusal(b,
                                rocke_build_batched_transpose2d_new(&b, nullptr, "gfx950"),
                                "build NULL spec",
                                "NULL spec");
    std::memset(&b, 0x5a, sizeof(b));
    ok &= check_builder_refusal(b,
                                rocke_build_batched_transpose2d_new(&b, &null_dtype, "gfx950"),
                                "build NULL dtype",
                                "unsupported dtype None");
    // NULL arch is the Python default (gfx950); NULL name is None.
    ok &= build_ok(b, rocke_build_batched_transpose2d_new(&b, &spec, nullptr), "build NULL arch");
    ok &= build_ok(
        b, rocke_build_batched_transpose2d_new(&b, &null_name, "gfx950"), "build NULL name");
    // The _ex entry: a kernel name and a float work-group size replace what the
    // spec derives (the Python builder's output for a float tile).
    ok &= check(rocke_build_batched_transpose2d_ex(nullptr, &spec, "gfx950", "n", true) == nullptr,
                "build_ex NULL builder");
    ok &= check_builder_refusal(
        b,
        rocke_build_batched_transpose2d_ex(&b, nullptr, "gfx950", "n", true),
        "build_ex NULL spec",
        "NULL spec");
    {
        rocke_kernel_def_t* k
            = rocke_build_batched_transpose2d_ex(&b, &spec, "gfx950", "custom/name", true);
        char* text = nullptr;
        const bool good = k != nullptr && rocke_ir_builder_ok(&b)
                          && rocke_ir_serialize(k, &text) == ROCKE_OK && text != nullptr
                          && contains(text, "kernel @custom/name ")
                          && contains(text, "max_workgroup_size = f:512.0");
        ok &= check(good, "build_ex names the kernel and records a float work-group size");
        std::free(text);
        rocke_ir_builder_free(&b);
    }
    return ok;
}

bool test_refusals_and_limits()
{
    bool ok = true;
    const auto spec = rocke_batched_transpose2d_spec_default();
    char reason[2048] = {};
    rocke_ir_builder_t b;

    // The validator's reasons, in its order.
    auto s = spec;
    s.dtype = "f32";
    ok &= check(!rocke_batched_transpose2d_is_valid_spec(&s, "gfx950", reason, sizeof(reason))
                    && std::strcmp(reason, "unsupported dtype 'f32'") == 0,
                "dtype refused");
    ok &= check_builder_refusal(b,
                                rocke_build_batched_transpose2d_new(&b, &s, "gfx950"),
                                "build refuses dtype",
                                "invalid batched_transpose2d spec: unsupported dtype 'f32'");
    s = spec;
    s.tile_m = 32;
    s.tile_n = 32;
    s.vec = 3;
    ok &= check(!rocke_batched_transpose2d_is_valid_spec(&s, "gfx950", reason, sizeof(reason))
                    && std::strcmp(reason, "block_size 341 not in {64, 256, 128, 512, 1024}") == 0,
                "block_size refused");
    s = spec;
    s.tile_m = 32;
    s.tile_n = 16;
    s.vec = 4;
    ok &= check(!rocke_batched_transpose2d_is_valid_spec(&s, "gfx950", reason, sizeof(reason))
                    && std::strcmp(reason, "non-square tiles not yet supported") == 0,
                "non-square refused");
    s = spec;
    s.tile_m = 128; // 128 * 2 / 4 = 64 is an allowed block size
    s.tile_n = 2;
    s.vec = 4;
    ok &= check(!rocke_batched_transpose2d_is_valid_spec(&s, "gfx950", reason, sizeof(reason))
                    && std::strcmp(reason, "tile_m/tile_n must be in {16, 32, 64}") == 0,
                "tile outside {16, 32, 64} refused");
    s = spec;
    s.vec = 16;
    ok &= check(!rocke_batched_transpose2d_is_valid_spec(&s, "gfx950", reason, sizeof(reason))
                    && std::strcmp(reason, "vec 16 not in {8, 2, 4}") == 0,
                "vec refused");
    // vec == 0 must not divide by zero; it is the Python's ZeroDivisionError.
    s = spec;
    s.vec = 0;
    ok &= check(!rocke_batched_transpose2d_is_valid_spec(&s, "gfx950", reason, sizeof(reason))
                    && std::strcmp(reason, "integer division or modulo by zero") == 0,
                "vec 0 refused, no division");
    ok &= check(rocke_batched_transpose2d_block_size(&s) == 0, "block_size of vec 0");
    ok &= check_builder_refusal(b,
                                rocke_build_batched_transpose2d_new(&b, &s, "gfx950"),
                                "build vec 0",
                                "integer division or modulo by zero");
    // The arch is checked before the division, as in Python.
    ok &= check(!rocke_batched_transpose2d_is_valid_spec(&s, "gfx000", reason, sizeof(reason))
                    && contains(reason, kUnknownArchHead),
                "unknown arch before vec 0");
    // Negative tiles floor, as Python's //.
    s = spec;
    s.tile_m = -3;
    s.tile_n = 1;
    s.vec = 2;
    ok &= check(rocke_batched_transpose2d_block_size(&s) == -2, "negative block_size floors");
    ok &= check(!rocke_batched_transpose2d_is_valid_spec(&s, "gfx950", reason, sizeof(reason))
                    && std::strcmp(reason, "block_size -2 not in {64, 256, 128, 512, 1024}") == 0,
                "negative block_size quoted");

    // Huge tiles: the product, the quotient and the LDS size are Python's
    // (unwrapped) numbers.
    s = spec;
    s.tile_m = INT_MAX;
    s.tile_n = INT_MAX;
    s.vec = 2;
    char want[160];
    const long long huge = ((long long)INT_MAX * INT_MAX) / 2;
    std::snprintf(want, sizeof(want), "block_size %lld not in {64, 256, 128, 512, 1024}", huge);
    ok &= check(!rocke_batched_transpose2d_is_valid_spec(&s, "gfx950", reason, sizeof(reason))
                    && std::strcmp(reason, want) == 0,
                "huge block_size quoted whole");
    ok &= check(rocke_batched_transpose2d_block_size(&s) == 0, "block_size past a C int is 0");
    s.tile_m = INT_MIN;
    s.vec = -2; // INT_MIN * INT_MAX is negative, // -2 is positive
    const long long huge2 = ((long long)INT_MIN * INT_MAX) / -2;
    std::snprintf(want, sizeof(want), "block_size %lld not in {64, 256, 128, 512, 1024}", huge2);
    ok &= check(!rocke_batched_transpose2d_is_valid_spec(&s, "gfx950", reason, sizeof(reason))
                    && std::strcmp(reason, want) == 0,
                "huge block_size with a negative vec quoted whole");
    s = spec;
    s.dtype = "f32";
    s.tile_m = INT_MAX;
    s.tile_n = INT_MAX;
    s.vec = 2;
    ok &= check(!rocke_batched_transpose2d_is_valid_spec(&s, "gfx950", reason, sizeof(reason))
                    && std::strcmp(reason, "unsupported dtype 'f32'") == 0,
                "dtype is checked before a huge block_size");
    s = spec;
    s.lds_pad = INT_MAX;
    std::snprintf(want, sizeof(want), "LDS staging %lld > ", 64LL * (64LL + INT_MAX) * 2LL);
    ok &= check(!rocke_batched_transpose2d_is_valid_spec(&s, "gfx950", reason, sizeof(reason))
                    && contains(reason, want) && contains(reason, " cap on gfx950"),
                "huge LDS size quoted whole");
    // A negative pad passes the cap, as in Python; the build must neither
    // crash nor accept a kernel it did not build.
    s = spec;
    s.lds_pad = INT_MIN;
    ok &= check(rocke_batched_transpose2d_is_valid_spec(&s, "gfx950", reason, sizeof(reason)),
                "negative lds_pad passes the validator");
    {
        rocke_kernel_def_t* k = rocke_build_batched_transpose2d_new(&b, &s, "gfx950");
        ok &= check((k != nullptr) == rocke_ir_builder_ok(&b),
                    "negative lds_pad build is consistent");
        rocke_ir_builder_free(&b);
    }

    // The builder's own refusals.
    ok &= check_builder_refusal(b,
                                rocke_build_batched_transpose2d_new(&b, &spec, "gfx000"),
                                "unknown arch build",
                                kUnknownArchHead);
    // The full unknown-arch reason fits a caller buffer (longer than the
    // builder's 256-byte error record).
    ok &= check(!rocke_batched_transpose2d_is_valid_spec(&spec, "gfx000", reason, sizeof(reason))
                    && std::strlen(reason) > 255 && reason[std::strlen(reason) - 1] == '"',
                "unknown arch reason carried whole");

    // Output buffers: undersized fails with ROCKE_ERR_VALUE, never truncates.
    char tiny[8];
    std::memset(tiny, 'x', sizeof(tiny));
    ok &= check(rocke_batched_transpose2d_kernel_name(&spec, tiny, sizeof(tiny)) == ROCKE_ERR_VALUE
                    && tiny[0] == '\0',
                "kernel_name undersized buffer");
    ok &= check(rocke_batched_transpose2d_kernel_name(&spec, tiny, 0) == ROCKE_ERR_VALUE,
                "kernel_name empty buffer");
    char exact[64];
    const size_t n = std::strlen(kDefaultName);
    ok &= check(rocke_batched_transpose2d_kernel_name(&spec, exact, n + 1) == ROCKE_OK,
                "kernel_name exact fit");
    ok &= check(rocke_batched_transpose2d_kernel_name(&spec, exact, n) == ROCKE_ERR_VALUE,
                "kernel_name one byte short");

    // A long name has no limit: kernel_name and the build carry it whole.
    const std::string huge_name(5000, 'n');
    s = spec;
    s.name = huge_name.c_str();
    static char big[8192];
    ok &= check(rocke_batched_transpose2d_kernel_name(&s, big, sizeof(big)) == ROCKE_OK
                    && std::strlen(big) == 5000 + std::strlen("_f16_64x64_v8_p8"),
                "kernel_name long prefix");
    ok &= build_ok(b, rocke_build_batched_transpose2d_new(&b, &s, "gfx950"), "long name build");

    // The valid builds, every dtype spelling, tile and vec.
    for(const char* dtype : {"bf16", "fp16", "f16"})
    {
        const int combos[][2] = {{16, 2}, {16, 4}, {32, 2}, {32, 4}, {32, 8}, {64, 4}, {64, 8}};
        for(const auto& c : combos)
        {
            s = spec;
            s.dtype = dtype;
            s.tile_m = c[0];
            s.tile_n = c[0];
            s.vec = c[1];
            ok &= build_ok(b, rocke_build_batched_transpose2d_new(&b, &s, "gfx950"), "valid");
        }
    }
    s = spec;
    ok &= build_ok(b, rocke_build_batched_transpose2d_new(&b, &s, "gfx1151"), "valid gfx1151");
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

rocke_kernel_def_t* build_for_sweep(const rocke_batched_transpose2d_spec_t& spec, const char* arch)
{
    std::memset(&g_builder, 0, sizeof(g_builder));
    rocke_kernel_def_t* k = rocke_build_batched_transpose2d_new(&g_builder, &spec, arch);
    disarm();
    return k;
}

bool test_allocation_failures()
{
    bool ok = true;
    const auto spec = rocke_batched_transpose2d_spec_default();

    // build: a failed allocation is a refusal (NULL kernel, sticky error), and
    // the builder is still freeable. A build the injection did not hit is whole.
    ok &= sweep_allocation_failures(
        "build",
        true,
        [&]() { return build_for_sweep(spec, "gfx950"); },
        [&](rocke_kernel_def_t* k) {
            const bool reported = k == nullptr && !rocke_ir_builder_ok(&g_builder);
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
                = rocke_batched_transpose2d_kernel_name(&spec, name_out, sizeof(name_out));
            disarm();
            return st;
        },
        [&](rocke_status_t st) { return st != ROCKE_OK && name_out[0] == '\0'; },
        [&](rocke_status_t st) {
            return check(st == ROCKE_OK && std::strcmp(name_out, kDefaultName) == 0,
                         "kernel_name without a failed allocation");
        });

    // is_valid_spec: false with a non-empty reason (the text or "out of memory")
    // on a refusal; on an accept, false with a reason when an allocation fails.
    auto bad = spec;
    bad.dtype = "f32";
    static char reason[1024];
    ok &= sweep_allocation_failures(
        "is_valid_spec refusal",
        true,
        [&]() {
            reason[0] = '\0';
            const bool v
                = rocke_batched_transpose2d_is_valid_spec(&bad, "gfx950", reason, sizeof(reason));
            disarm();
            return v;
        },
        [&](bool v) { return !v && reason[0] != '\0'; },
        [&](bool v) {
            return check(!v && std::strcmp(reason, "unsupported dtype 'f32'") == 0,
                         "validate refusal text");
        });
    ok &= sweep_allocation_failures(
        "is_valid_spec accept",
        true,
        [&]() {
            reason[0] = '\0';
            const bool v
                = rocke_batched_transpose2d_is_valid_spec(&spec, "gfx950", reason, sizeof(reason));
            disarm();
            return v;
        },
        [&](bool v) { return !v && reason[0] != '\0'; },
        [&](bool v) { return check(v && std::strcmp(reason, "ok") == 0, "validate accept"); });
    ok &= sweep_allocation_failures(
        "is_valid_spec unknown arch",
        false,
        [&]() {
            reason[0] = '\0';
            const bool v
                = rocke_batched_transpose2d_is_valid_spec(&spec, "gfx000", reason, sizeof(reason));
            disarm();
            return v;
        },
        [&](bool v) { return !v && reason[0] != '\0'; },
        [&](bool v) { return check(!v && std::strlen(reason) > 255, "arch refusal text whole"); });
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
        ok &= test_refusals_and_limits();
        ok &= test_allocation_failures();
    };
    run_all();
    const long live_before = g_live_allocs;
    run_all();
    ok &= no_leak_since(live_before);
    if(ok)
        std::printf("rocke_batched_transpose_safety: ok\n");
    return ok ? 0 : 1;
}
