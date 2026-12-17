// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * Host-only safety test for the gfx1250 greedy sampler C++ twin: every C entry
 * the twin exports (spec_validate, spec_kernel_name, spec_default, the grid and
 * the build entry) under NULL arguments, undersized buffers, control characters,
 * the C int extremes, and a sweep that makes the Nth allocation fail (a failed
 * allocation must become a refusal, never an escape or a crash through the
 * extern "C" boundary). The failure is injected at malloc on glibc (the
 * builder's arena and the serializer's buffers included), at operator new
 * elsewhere. Leaks are not detected here: the rocke_qwen3_sampler_safety_asan
 * CTest runs this program under AddressSanitizer with leak detection.
 */
#include "rocke/instance_qwen3_sampler.h"
#include "rocke/ir.h"
#include "rocke/ir_serialize.h"

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>

namespace
{

// ---------------------------------------------------------------------------
// Allocation-failure injection: the Nth allocation after arm() fails.
// ---------------------------------------------------------------------------
long g_count = 0;
long g_fail_at = 0; // 0 = never fail

void arm(long n)
{
    g_count = 0;
    g_fail_at = n;
}

bool fired()
{
    return g_fail_at != 0 && g_count >= g_fail_at;
}

void disarm()
{
    g_fail_at = 0;
}

} // namespace

// The failure is injected at malloc where the C library lets a program replace
// it (glibc, not under a sanitizer): that covers the builder's arena and the
// serializer's buffers (C malloc) as well as std::string / std::vector (operator
// new calls malloc). Elsewhere it is the Nth operator new, which covers the C++
// side only.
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

static bool inject_malloc_failure()
{
    const long c = ++g_count;
    return g_fail_at != 0 && c == g_fail_at;
}
void* malloc(size_t n)
{
    if(inject_malloc_failure())
        return nullptr;
    void* r = __libc_malloc(n);
    if(r != nullptr)
        ++g_live_allocs;
    return r;
}
void* calloc(size_t a, size_t b)
{
    if(inject_malloc_failure())
        return nullptr;
    void* r = __libc_calloc(a, b);
    if(r != nullptr)
        ++g_live_allocs;
    return r;
}
void* realloc(void* p, size_t n)
{
    if(inject_malloc_failure())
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

void* operator new(std::size_t n)
{
    void* p = std::malloc(n != 0 ? n : 1);
    if(p == nullptr)
        throw std::bad_alloc();
    return p;
}
#else
void* operator new(std::size_t n)
{
    const long c = ++g_count;
    if(g_fail_at != 0 && c == g_fail_at)
        throw std::bad_alloc();
    void* p = std::malloc(n != 0 ? n : 1);
    if(p == nullptr)
        throw std::bad_alloc();
    return p;
}
#endif

void* operator new[](std::size_t n)
{
    return operator new(n);
}

void operator delete(void* p) noexcept
{
    std::free(p);
}

void operator delete[](void* p) noexcept
{
    std::free(p);
}

void operator delete(void* p, std::size_t) noexcept
{
    std::free(p);
}

void operator delete[](void* p, std::size_t) noexcept
{
    std::free(p);
}

namespace
{

constexpr long kMaxSweep = 2000;
const char* const kDtypeReason = "logits_dtype must be f32/bf16/fp16";
const char* const kBlockReason = "block_size must be a power of two";

bool check(bool cond, const char* msg)
{
    if(!cond)
        std::fprintf(stderr, "FAIL: %s\n", msg);
    return cond;
}

bool builder_refused(rocke_ir_builder_t& b, rocke_kernel_def_t* k, const char* label)
{
    const char* err = rocke_ir_builder_error(&b);
    const bool ok = k == nullptr && !rocke_ir_builder_ok(&b) && err != nullptr && err[0] != '\0';
    if(!ok)
        std::fprintf(stderr,
                     "FAIL [%s]: expected a refusal, got k=%p ok=%d err='%s'\n",
                     label,
                     static_cast<void*>(k),
                     int(rocke_ir_builder_ok(&b)),
                     err != nullptr ? err : "");
    rocke_ir_builder_free(&b);
    return ok;
}

bool test_defaults_and_grid()
{
    bool ok = true;
    const rocke_qwen3_sampler_spec_t d = rocke_qwen3_sampler_spec_default();
    ok &= check(d.logits_dtype != nullptr && std::strcmp(d.logits_dtype, "f32") == 0,
                "default logits_dtype");
    ok &= check(d.block_size == 256, "default block_size");
    ok &= check(d.name != nullptr && std::strcmp(d.name, "rocke_gfx1250_qwen3_greedy_sampler") == 0,
                "default name");

    int grid[3] = {-1, -1, -1};
    ok &= check(rocke_qwen3_sampler_qwen3_greedy_sampler_grid(7, &d, grid) && grid[0] == 7
                    && grid[1] == 1 && grid[2] == 1,
                "grid is (num_tokens, 1, 1)");
    ok &= check(!rocke_qwen3_sampler_qwen3_greedy_sampler_grid(7, &d, nullptr),
                "grid refuses a NULL out");
    ok &= check(rocke_qwen3_sampler_qwen3_greedy_sampler_grid(3, nullptr, grid) && grid[0] == 3,
                "grid does not read the spec");
    return ok;
}

bool test_null_arguments()
{
    bool ok = true;
    const rocke_qwen3_sampler_spec_t d = rocke_qwen3_sampler_spec_default();
    char reason[128];
    char name[128];

    // validate
    reason[0] = 'x';
    ok &= check(!rocke_qwen3_sampler_spec_validate(nullptr, reason, sizeof reason)
                    && reason[0] != '\0',
                "validate: NULL spec is refused with a reason");
    ok &= check(!rocke_qwen3_sampler_spec_validate(nullptr, nullptr, 0),
                "validate: NULL spec with no reason buffer");
    ok &= check(rocke_qwen3_sampler_spec_validate(&d, nullptr, 0),
                "validate: a valid spec needs no reason buffer");
    ok &= check(rocke_qwen3_sampler_spec_validate(&d, reason, 0),
                "validate: a valid spec with cap 0");
    rocke_qwen3_sampler_spec_t bad = d;
    bad.logits_dtype = nullptr;
    reason[0] = '\0';
    ok &= check(!rocke_qwen3_sampler_spec_validate(&bad, reason, sizeof reason)
                    && std::strcmp(reason, kDtypeReason) == 0,
                "validate: NULL logits_dtype is the dtype refusal");
    bad = d;
    bad.block_size = 3;
    char tiny[4] = {'x', 'x', 'x', 'x'};
    ok &= check(!rocke_qwen3_sampler_spec_validate(&bad, tiny, sizeof tiny) && tiny[3] == '\0',
                "validate: a short reason buffer stays NUL-terminated");
    ok &= check(!rocke_qwen3_sampler_spec_validate(&bad, nullptr, 0),
                "validate: a refusal with no reason buffer");

    // kernel_name
    ok &= check(rocke_qwen3_sampler_spec_kernel_name(nullptr, name, sizeof name) != ROCKE_OK,
                "kernel_name: NULL spec");
    ok &= check(rocke_qwen3_sampler_spec_kernel_name(&d, nullptr, sizeof name) == ROCKE_ERR_VALUE,
                "kernel_name: NULL out");
    ok &= check(rocke_qwen3_sampler_spec_kernel_name(&d, name, 0) == ROCKE_ERR_VALUE,
                "kernel_name: cap 0");
    name[0] = 'x';
    ok &= check(rocke_qwen3_sampler_spec_kernel_name(&d, name, 8) == ROCKE_ERR_VALUE
                    && name[0] == '\0',
                "kernel_name: an undersized buffer is refused, not truncated");
    bad = d;
    bad.logits_dtype = nullptr;
    ok &= check(rocke_qwen3_sampler_spec_kernel_name(&bad, name, sizeof name) != ROCKE_OK,
                "kernel_name: NULL logits_dtype");
    bad = d;
    bad.name = nullptr; // Python's None: dropped by kernel_name_join
    ok &= check(rocke_qwen3_sampler_spec_kernel_name(&bad, name, sizeof name) == ROCKE_OK
                    && std::strcmp(name, "f32_bs256") == 0,
                "kernel_name: a NULL name is the empty name");
    bad.name = "";
    ok &= check(rocke_qwen3_sampler_spec_kernel_name(&bad, name, sizeof name) == ROCKE_OK
                    && std::strcmp(name, "f32_bs256") == 0,
                "kernel_name: an empty name is dropped");
    bad.name = "a/b";
    ok &= check(rocke_qwen3_sampler_spec_kernel_name(&bad, name, sizeof name) == ROCKE_OK
                    && std::strcmp(name, "a_b_f32_bs256") == 0,
                "kernel_name: '/' becomes '_'");
    // Python joins a name of any length: a long name builds, a short buffer is
    // refused (never cut).
    const std::string huge(100000, 'k');
    bad.name = huge.c_str();
    std::string big(huge.size() + 64, '\0');
    ok &= check(rocke_qwen3_sampler_spec_kernel_name(&bad, &big[0], big.size()) == ROCKE_OK
                    && std::string(big.c_str()) == huge + "_f32_bs256",
                "kernel_name: a 100000-character name is built whole");
    char shorter[4096];
    ok &= check(rocke_qwen3_sampler_spec_kernel_name(&bad, shorter, sizeof shorter)
                        == ROCKE_ERR_VALUE
                    && shorter[0] == '\0',
                "kernel_name: a long name in a short buffer is refused, not cut");

    // build
    rocke_ir_builder_t b;
    ok &= check(rocke_build_qwen3_greedy_sampler_new(nullptr, &d, "gfx1250") == nullptr,
                "build: NULL builder");
    ok &= builder_refused(
        b, rocke_build_qwen3_greedy_sampler_new(&b, nullptr, "gfx1250"), "build: NULL spec");
    rocke_ir_builder_t b2;
    ok &= builder_refused(
        b2, rocke_build_qwen3_greedy_sampler_new(&b2, &d, "gfx000"), "build: unknown arch");
    rocke_ir_builder_t b3;
    ok &= check(rocke_build_qwen3_greedy_sampler_new(&b3, &bad, "gfx1250") != nullptr
                    && rocke_ir_builder_ok(&b3),
                "build: a long name builds");
    rocke_ir_builder_free(&b3);
    rocke_ir_builder_t b4;
    bad = d;
    bad.logits_dtype = nullptr;
    ok &= builder_refused(
        b4, rocke_build_qwen3_greedy_sampler_new(&b4, &bad, "gfx1250"), "build: NULL dtype");
    return ok;
}

bool test_validation_domain()
{
    bool ok = true;
    char reason[256];
    rocke_qwen3_sampler_spec_t s = rocke_qwen3_sampler_spec_default();

    const char* const accepted_dtypes[] = {"f32", "fp32", "bf16", "fp16", "f16"};
    for(const char* dt : accepted_dtypes)
    {
        s.logits_dtype = dt;
        ok &= check(rocke_qwen3_sampler_spec_validate(&s, reason, sizeof reason), dt);
    }
    const char* const refused_dtypes[] = {"f64", "", "F32", "fp16\n", "f32 ", "\x1b"};
    for(const char* dt : refused_dtypes)
    {
        s.logits_dtype = dt;
        reason[0] = '\0';
        ok &= check(!rocke_qwen3_sampler_spec_validate(&s, reason, sizeof reason)
                        && std::strcmp(reason, kDtypeReason) == 0,
                    "refused dtype");
    }
    s = rocke_qwen3_sampler_spec_default();

    // 0 passes Python's mask (0 & -1 == 0); negatives and INT_MIN do not.
    const int accepted[] = {0, 1, 2, 64, 256, 1024, 1 << 30};
    for(int bs : accepted)
    {
        s.block_size = bs;
        ok &= check(rocke_qwen3_sampler_spec_validate(&s, reason, sizeof reason),
                    "accepted block_size");
    }
    const int refused[] = {3, 6, -1, -8, -64, INT_MIN, INT_MAX, INT_MIN + 1, (1 << 30) + 1};
    for(int bs : refused)
    {
        s.block_size = bs;
        reason[0] = '\0';
        ok &= check(!rocke_qwen3_sampler_spec_validate(&s, reason, sizeof reason)
                        && std::strcmp(reason, kBlockReason) == 0,
                    "refused block_size");
    }
    // The dtype is judged first.
    s.logits_dtype = "f64";
    s.block_size = 3;
    reason[0] = '\0';
    ok &= check(!rocke_qwen3_sampler_spec_validate(&s, reason, sizeof reason)
                    && std::strcmp(reason, kDtypeReason) == 0,
                "dtype is judged before block_size");

    // Control characters in the kernel name build (Python does the same).
    s = rocke_qwen3_sampler_spec_default();
    s.name = "rocke_sampler\nx\ty\x7f";
    rocke_ir_builder_t b;
    rocke_kernel_def_t* k = rocke_build_qwen3_greedy_sampler_new(&b, &s, "gfx1250");
    ok &= check(k != nullptr && rocke_ir_builder_ok(&b), "control characters in the name build");
    rocke_ir_builder_free(&b);
    return ok;
}

bool test_valid_smoke()
{
    bool ok = true;
    const rocke_qwen3_sampler_spec_t d = rocke_qwen3_sampler_spec_default();
    char name[256] = {};
    ok &= check(rocke_qwen3_sampler_spec_kernel_name(&d, name, sizeof name) == ROCKE_OK
                    && std::strcmp(name, "rocke_gfx1250_qwen3_greedy_sampler_f32_bs256") == 0,
                "default kernel name");

    const char* const arches[] = {"gfx1250", "gfx950", "gfx942", nullptr /* default */};
    for(const char* arch : arches)
    {
        rocke_ir_builder_t b;
        rocke_kernel_def_t* k = rocke_build_qwen3_greedy_sampler_new(&b, &d, arch);
        char* text = nullptr;
        bool step = check(k != nullptr && rocke_ir_builder_ok(&b), "valid build");
        if(step)
            step &= check(rocke_ir_serialize(k, &text) == ROCKE_OK && text != nullptr
                              && text[0] != '\0',
                          "valid serialize");
        std::free(text);
        rocke_ir_builder_free(&b);
        ok &= step;
    }
    return ok;
}

// Fail the Nth allocation of `call` for N = 1, 2, ... until one call completes
// without reaching the Nth allocation. `on_fired` judges a failed call,
// `on_done` the completed one.
template <class Call, class OnFired, class OnDone>
bool sweep(const char* label, Call call, OnFired on_fired, OnDone on_done)
{
    bool ok = true;
    for(long n = 1; n <= kMaxSweep; ++n)
    {
        arm(n);
        auto result = call();
        const bool was_fired = fired();
        disarm();
        if(was_fired)
        {
            if(!on_fired(result))
            {
                std::fprintf(stderr, "FAIL [%s]: bad refusal at allocation %ld\n", label, n);
                return false;
            }
            continue;
        }
        // The call must have allocated at least once, or nothing was swept.
        ok &= check(n > 1, "sweep: the call made no allocation to fail");
        std::printf("  sweep %-22s %ld allocation failures injected\n", label, n - 1);
        ok &= on_done(result);
        return ok;
    }
    std::fprintf(stderr, "FAIL [%s]: sweep did not end in %ld allocations\n", label, kMaxSweep);
    return false;
}

bool test_allocation_failures()
{
    bool ok = true;
    const rocke_qwen3_sampler_spec_t d = rocke_qwen3_sampler_spec_default();
    rocke_qwen3_sampler_spec_t refused = d;
    refused.block_size = 3;
    rocke_qwen3_sampler_spec_t refused_dtype = d;
    refused_dtype.logits_dtype = "f64";

    // validate on a refused spec: the exception text is a std::string, so an
    // allocation can fail while the refusal is being made.
    for(const rocke_qwen3_sampler_spec_t* s : {&refused, &refused_dtype})
    {
        char reason[128];
        ok &= sweep(
            "validate",
            [&]() {
                reason[0] = '\0';
                return rocke_qwen3_sampler_spec_validate(s, reason, sizeof reason);
            },
            [&](bool accepted) { return !accepted && reason[0] != '\0'; },
            [&](bool accepted) {
                return check(!accepted && reason[0] != '\0', "validate: completes as refused");
            });
    }

    // kernel_name: a failed allocation is an error status and an emptied buffer.
    {
        char name[256];
        ok &= sweep(
            "kernel_name",
            [&]() {
                name[0] = 'x';
                return rocke_qwen3_sampler_spec_kernel_name(&d, name, sizeof name);
            },
            [&](rocke_status_t st) { return st != ROCKE_OK && name[0] == '\0'; },
            [&](rocke_status_t st) {
                return check(
                    st == ROCKE_OK
                        && std::strcmp(name, "rocke_gfx1250_qwen3_greedy_sampler_f32_bs256") == 0,
                    "kernel_name: completes");
            });
    }

    // kernel_name over a long name: the join buffer is sized from the inputs, so
    // its allocation (and the strings around it) can fail too.
    {
        const std::string longname(5000, 'n');
        rocke_qwen3_sampler_spec_t ls = d;
        ls.name = longname.c_str();
        std::string out(longname.size() + 64, '\0');
        ok &= sweep(
            "kernel_name (long)",
            [&]() {
                out[0] = 'x';
                return rocke_qwen3_sampler_spec_kernel_name(&ls, &out[0], out.size());
            },
            [&](rocke_status_t st) { return st != ROCKE_OK && out[0] == '\0'; },
            [&](rocke_status_t st) {
                return check(st == ROCKE_OK && std::string(out.c_str()) == longname + "_f32_bs256",
                             "kernel_name: a long name completes");
            });
    }

    // build: a refusal recorded on the builder, which the caller frees.
    {
        rocke_ir_builder_t b;
        ok &= sweep(
            "build",
            [&]() {
                std::memset(&b, 0, sizeof b);
                return rocke_build_qwen3_greedy_sampler_new(&b, &d, "gfx1250");
            },
            [&](rocke_kernel_def_t* k) {
                const char* err = rocke_ir_builder_error(&b);
                const bool refusal
                    = k == nullptr && !rocke_ir_builder_ok(&b) && err != nullptr && err[0] != '\0';
                rocke_ir_builder_free(&b);
                return refusal;
            },
            [&](rocke_kernel_def_t* k) {
                const bool built = check(k != nullptr && rocke_ir_builder_ok(&b),
                                         "build: completes without failure");
                rocke_ir_builder_free(&b);
                return built;
            });
    }

    // build, refused spec: the refusal itself allocates.
    {
        rocke_ir_builder_t b;
        ok &= sweep(
            "build (refused spec)",
            [&]() {
                std::memset(&b, 0, sizeof b);
                return rocke_build_qwen3_greedy_sampler_new(&b, &refused, "gfx1250");
            },
            [&](rocke_kernel_def_t* k) {
                const bool refusal = k == nullptr && !rocke_ir_builder_ok(&b);
                rocke_ir_builder_free(&b);
                return refusal;
            },
            [&](rocke_kernel_def_t* k) {
                const bool refusal = check(k == nullptr && !rocke_ir_builder_ok(&b),
                                           "build: a refused spec stays refused");
                rocke_ir_builder_free(&b);
                return refusal;
            });
    }
    return ok;
}

} // namespace

// A kernel pointer is never returned together with a recorded builder error
// (the header: NULL for every refusal): sweep a spread of specs, valid and
// refused, and check `kernel != NULL` implies the builder is clean.
static bool test_no_kernel_with_a_builder_error()
{
    bool ok = true;
    int built = 0;
    int refused = 0;
    for(int bs : {-8, 0, 1, 2, 3, 64, 256, 1024, 4096, 1 << 20})
        for(const char* dtype : {"f32", "bf16", "fp16", "f64"})
            for(const char* arch : {"gfx1250", "gfx942", "gfx000"})
            {
                rocke_qwen3_sampler_spec_t s = rocke_qwen3_sampler_spec_default();
                s.block_size = bs;
                s.logits_dtype = dtype;
                rocke_ir_builder_t b;
                std::memset(&b, 0, sizeof b);
                rocke_kernel_def_t* k = rocke_build_qwen3_greedy_sampler_new(&b, &s, arch);
                if(k != nullptr && !rocke_ir_builder_ok(&b))
                {
                    std::fprintf(stderr,
                                 "FAIL: a kernel came back with a builder error: %s\n",
                                 rocke_ir_builder_error(&b));
                    ok = false;
                }
                (k != nullptr ? built : refused) += 1;
                rocke_ir_builder_free(&b);
            }
    ok &= (built > 0 && refused > 0);
    if(!ok)
        std::fprintf(stderr, "FAIL: sweep built %d, refused %d\n", built, refused);
    return ok;
}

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
        ok &= test_defaults_and_grid();
        ok &= test_null_arguments();
        ok &= test_validation_domain();
        ok &= test_valid_smoke();
        ok &= test_allocation_failures();
        ok &= test_no_kernel_with_a_builder_error();
    };
    run_all();
    const long live_before = g_live_allocs;
    run_all();
    ok &= no_leak_since(live_before);
    if(!ok)
        return 1;
    std::puts("qwen3_sampler_safety: PASS");
    return 0;
}
