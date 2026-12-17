// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * Host-only safety test of the gfx1250 token-embedding C++ twin
 * (cpp/instances/gfx1250/qwen3_token_embedding.cpp): every extern "C" entry it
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
#include "rocke/instance_qwen3_token_embedding.h"
#include "rocke/ir_serialize.h"

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <string_view>
#include <vector>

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

bool test_defaults()
{
    bool ok = true;
    const auto s = rocke_qwen3_token_embedding_spec_default();
    ok &= check(s.hidden == 2048 && s.vec == 8 && s.block_size == 256, "default ints");
    ok &= check(s.dtype != nullptr && std::strcmp(s.dtype, "bf16") == 0, "default dtype");
    ok &= check(s.name != nullptr
                    && std::strcmp(s.name, "rocke_gfx1250_qwen3_token_embedding") == 0,
                "default name");
    char reason[256] = {};
    ok &= check(rocke_qwen3_token_embedding_spec_validate(&s, reason, sizeof(reason)),
                "default spec validates");
    ok &= check(rocke_qwen3_token_embedding_arch_supported("gfx1250", reason, sizeof(reason)),
                "gfx1250 supported");
    return ok;
}

bool test_null_arguments()
{
    bool ok = true;
    const auto spec = rocke_qwen3_token_embedding_spec_default();
    char reason[256] = {};
    char name[256] = {};

    // spec_validate: NULL spec is a refusal with a reason; NULL / empty reason
    // buffers are tolerated.
    ok &= check(!rocke_qwen3_token_embedding_spec_validate(nullptr, reason, sizeof(reason))
                    && reason[0] != '\0',
                "validate NULL spec refused with a reason");
    ok &= check(!rocke_qwen3_token_embedding_spec_validate(nullptr, nullptr, 0),
                "validate NULL spec and NULL reason");
    auto bad = spec;
    bad.vec = 3;
    ok &= check(!rocke_qwen3_token_embedding_spec_validate(&bad, nullptr, 0),
                "validate refusal with NULL reason");
    reason[0] = '\0';
    ok &= check(!rocke_qwen3_token_embedding_spec_validate(&bad, reason, 4)
                    && std::strlen(reason) == 3,
                "validate cuts a reason to the buffer and terminates it");
    auto null_dtype = spec;
    null_dtype.dtype = nullptr;
    reason[0] = '\0';
    ok &= check(!rocke_qwen3_token_embedding_spec_validate(&null_dtype, reason, sizeof(reason))
                    && reason[0] != '\0',
                "validate NULL dtype refused with a reason");
    // A NULL name is Python's None: valid.
    auto null_name = spec;
    null_name.name = nullptr;
    ok &= check(rocke_qwen3_token_embedding_spec_validate(&null_name, reason, sizeof(reason)),
                "validate NULL name (Python None) accepted");

    // kernel_name.
    ok &= check(rocke_qwen3_token_embedding_spec_kernel_name(nullptr, name, sizeof(name))
                    != ROCKE_OK,
                "kernel_name NULL spec");
    ok &= check(rocke_qwen3_token_embedding_spec_kernel_name(&spec, nullptr, 0) != ROCKE_OK,
                "kernel_name NULL out");
    ok &= check(rocke_qwen3_token_embedding_spec_kernel_name(&null_dtype, name, sizeof(name))
                    != ROCKE_OK,
                "kernel_name NULL dtype");
    ok &= check(rocke_qwen3_token_embedding_spec_kernel_name(&null_name, name, sizeof(name))
                        == ROCKE_OK
                    && std::strcmp(name, "h2048_bf16_v8") == 0,
                "kernel_name NULL name (Python None) drops the prefix");
    ok &= check(rocke_qwen3_token_embedding_spec_kernel_name(&spec, name, sizeof(name)) == ROCKE_OK
                    && std::strcmp(name, "rocke_gfx1250_qwen3_token_embedding_h2048_bf16_v8") == 0,
                "kernel_name default");

    // build: NULL builder, NULL spec.
    ok &= check(rocke_build_qwen3_token_embedding_new(nullptr, &spec, "gfx1250") == nullptr,
                "build NULL builder");
    rocke_ir_builder_t b;
    ok &= check_builder_refusal(
        b, rocke_build_qwen3_token_embedding_new(&b, nullptr, "gfx1250"), "build NULL spec");
    ok &= check_builder_refusal(
        b, rocke_build_qwen3_token_embedding_new(&b, &null_dtype, "gfx1250"), "build NULL dtype");
    // NULL arch is the Python default (gfx1250); NULL name is None.
    ok &= build_ok(b, rocke_build_qwen3_token_embedding_new(&b, &spec, nullptr), "build NULL arch");
    ok &= build_ok(
        b, rocke_build_qwen3_token_embedding_new(&b, &null_name, "gfx1250"), "build NULL name");

    // grid: NULL spec, NULL out.
    int out[3] = {-1, -1, -1};
    ok &= check(!rocke_qwen3_token_embedding_grid(4, nullptr, out), "grid NULL spec");
    ok &= check(!rocke_qwen3_token_embedding_grid(4, &spec, nullptr), "grid NULL out");
    ok &= check(rocke_qwen3_token_embedding_grid(4, &spec, out) && out[0] == 4 && out[1] == 1
                    && out[2] == 1,
                "grid default");

    // arch_supported: NULL arch is the default; NULL / empty reason tolerated.
    ok &= check(rocke_qwen3_token_embedding_arch_supported(nullptr, reason, sizeof(reason)),
                "arch_supported NULL arch");
    ok &= check(!rocke_qwen3_token_embedding_arch_supported("gfx000", nullptr, 0),
                "arch_supported unknown arch with NULL reason");
    reason[0] = '\0';
    ok &= check(!rocke_qwen3_token_embedding_arch_supported("gfx000", reason, sizeof(reason))
                    && contains(reason, "unknown gfx target 'gfx000'"),
                "arch_supported unknown arch reason");
    return ok;
}

bool test_refusals_and_limits()
{
    bool ok = true;
    const auto spec = rocke_qwen3_token_embedding_spec_default();
    char reason[1024] = {};
    rocke_ir_builder_t b;

    // The spec validator's three reasons, in its order.
    auto s = spec;
    s.dtype = "fp8";
    s.vec = 3;
    s.hidden = 1;
    ok &= check(!rocke_qwen3_token_embedding_spec_validate(&s, reason, sizeof(reason))
                    && std::strcmp(reason, "dtype must be fp16/bf16") == 0,
                "dtype checked first");
    s = spec;
    s.vec = 3;
    s.hidden = 100;
    ok &= check(!rocke_qwen3_token_embedding_spec_validate(&s, reason, sizeof(reason))
                    && std::strcmp(reason, "vec must be 1/2/4/8") == 0,
                "vec checked before hidden");
    for(int hidden : {0, -8, 100, INT_MIN})
    {
        s = spec;
        s.hidden = hidden;
        ok &= check(!rocke_qwen3_token_embedding_spec_validate(&s, reason, sizeof(reason))
                        && std::strcmp(reason, "hidden must be a positive multiple of vec") == 0,
                    "hidden refused");
        ok &= check_builder_refusal(b,
                                    rocke_build_qwen3_token_embedding_new(&b, &s, "gfx1250"),
                                    "build refuses bad hidden",
                                    "hidden must be a positive multiple of vec");
    }
    // vec == 0 must not divide by zero.
    s = spec;
    s.vec = 0;
    ok &= check(!rocke_qwen3_token_embedding_spec_validate(&s, reason, sizeof(reason))
                    && std::strcmp(reason, "vec must be 1/2/4/8") == 0,
                "vec 0 refused, no division");
    // INT_MAX is a multiple of vec only for vec == 1 (valid for the validator,
    // refused by the builder).
    s = spec;
    s.vec = 1;
    s.hidden = INT_MAX;
    ok &= check(rocke_qwen3_token_embedding_spec_validate(&s, reason, sizeof(reason)),
                "vec 1 with INT_MAX hidden passes the validator");
    ok &= check_builder_refusal(b,
                                rocke_build_qwen3_token_embedding_new(&b, &s, "gfx1250"),
                                "vec 1 refused by the builder",
                                "unsupported vector width for global_load_vN: 1");

    // The builder's own refusals.
    ok &= check_builder_refusal(b,
                                rocke_build_qwen3_token_embedding_new(&b, &spec, "gfx000"),
                                "unknown arch build",
                                "unknown gfx target 'gfx000'");
    // The full unknown-arch reason fits a caller buffer (longer than the
    // builder's 256-byte error record).
    ok &= check(!rocke_qwen3_token_embedding_arch_supported("gfx000", reason, sizeof(reason))
                    && std::strlen(reason) > 255 && reason[std::strlen(reason) - 1] == '"',
                "unknown arch reason carried whole");
    // A long arch string is embedded in the reason whole, not cut.
    const std::string long_arch = "gfx" + std::string(100000, '9');
    std::vector<char> long_reason(long_arch.size() * 4 + 8192);
    ok &= check(!rocke_qwen3_token_embedding_arch_supported(
                    long_arch.c_str(), long_reason.data(), long_reason.size())
                    && std::strlen(long_reason.data()) > long_arch.size() + 255
                    && contains(long_reason.data(), long_arch.c_str()),
                "long unknown arch reason carried whole");

    // The largest grid and a block of 0 (Python's ZeroDivisionError).
    int out[3] = {0, 0, 0};
    s = spec;
    s.block_size = 0;
    ok &= check(!rocke_qwen3_token_embedding_grid(4, &s, out), "grid block_size 0 refused");
    s = spec;
    s.vec = 0;
    ok &= check(!rocke_qwen3_token_embedding_grid(4, &s, out), "grid vec 0 refused");
    s = spec;
    s.block_size = 1; // INT_MAX tokens x 256 vectors each: one block per vector
    ok &= check(!rocke_qwen3_token_embedding_grid(INT_MAX, &s, out),
                "grid beyond a C int refused, never wrapped");
    ok &= check(rocke_qwen3_token_embedding_grid(INT_MAX, &spec, out) && out[0] == INT_MAX,
                "grid at the C int limit");
    ok &= check(rocke_qwen3_token_embedding_grid(0, &spec, out) && out[0] == 0, "grid 0 tokens");
    s = spec;
    s.block_size = 1;
    ok &= check(rocke_qwen3_token_embedding_grid(1, &s, out) && out[0] == 256, "grid block 1");

    // Output buffers: undersized fails with ROCKE_ERR_VALUE, never truncates.
    char tiny[8];
    std::memset(tiny, 'x', sizeof(tiny));
    ok &= check(rocke_qwen3_token_embedding_spec_kernel_name(&spec, tiny, sizeof(tiny))
                        == ROCKE_ERR_VALUE
                    && tiny[0] == '\0',
                "kernel_name undersized buffer");
    ok &= check(rocke_qwen3_token_embedding_spec_kernel_name(&spec, tiny, 0) == ROCKE_ERR_VALUE,
                "kernel_name empty buffer");
    char exact[64];
    const size_t n = std::strlen("rocke_gfx1250_qwen3_token_embedding_h2048_bf16_v8");
    ok &= check(rocke_qwen3_token_embedding_spec_kernel_name(&spec, exact, n + 1) == ROCKE_OK,
                "kernel_name exact fit");
    ok &= check(rocke_qwen3_token_embedding_spec_kernel_name(&spec, exact, n) == ROCKE_ERR_VALUE,
                "kernel_name one byte short");

    // A name of any length builds (the buffer is sized from the name), the
    // text intact; an undersized caller buffer still fails, never cuts.
    const char* const suffix = "_h2048_bf16_v8";
    for(size_t len : {1001, 1024, 5000, 100000})
    {
        const std::string long_name(len, 'n');
        s = spec;
        s.name = long_name.c_str();
        std::string big(len + 64, 'x');
        ok &= check(rocke_qwen3_token_embedding_spec_kernel_name(&s, &big[0], big.size())
                            == ROCKE_OK
                        && std::strlen(big.c_str()) == len + std::strlen(suffix)
                        && big.compare(0, len, long_name) == 0,
                    "kernel_name long prefix");
        ok &= check(rocke_qwen3_token_embedding_spec_kernel_name(&s, &big[0], len)
                        == ROCKE_ERR_VALUE,
                    "kernel_name long prefix, short buffer");
        ok &= build_ok(
            b, rocke_build_qwen3_token_embedding_new(&b, &s, "gfx1250"), "long name build");
    }

    // The valid builds, every dtype spelling and vec.
    for(const char* dtype : {"bf16", "fp16", "f16"})
        for(int vec : {2, 4, 8})
        {
            s = spec;
            s.dtype = dtype;
            s.vec = vec;
            ok &= build_ok(b, rocke_build_qwen3_token_embedding_new(&b, &s, "gfx1250"), "valid");
        }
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

rocke_kernel_def_t* build_for_sweep(const rocke_qwen3_token_embedding_spec_t& spec,
                                    const char* arch)
{
    std::memset(&g_builder, 0, sizeof(g_builder));
    rocke_kernel_def_t* k = rocke_build_qwen3_token_embedding_new(&g_builder, &spec, arch);
    disarm();
    return k;
}

// rocke_build_qwen3_token_embedding_ex: NULL opts is _new; a kernel name and a
// block_size attribute of every kind are recorded as given; a bad `b` / spec
// is refused as _new refuses it.
bool test_build_ex()
{
    bool ok = true;
    const auto spec = rocke_qwen3_token_embedding_spec_default();
    rocke_ir_builder_t b;
    ok &= check(rocke_build_qwen3_token_embedding_ex(nullptr, &spec, "gfx1250", nullptr) == nullptr,
                "ex NULL builder");
    ok &= check_builder_refusal(
        b, rocke_build_qwen3_token_embedding_ex(&b, nullptr, "gfx1250", nullptr), "ex NULL spec");
    ok &= build_ok(
        b, rocke_build_qwen3_token_embedding_ex(&b, &spec, nullptr, nullptr), "ex NULL opts");

    struct Case
    {
        rocke_qwen3_token_embedding_build_opts_t opts;
        const char* expect;
    };
    rocke_qwen3_token_embedding_build_opts_t o{};
    Case cases[4];
    o = {};
    o.kernel_name = "custom_h2048.0_name";
    cases[0] = {o, "kernel @custom_h2048.0_name {"};
    o = {};
    o.block_attr_kind = ROCKE_QWEN3_TOKEN_EMBEDDING_ATTR_BOOL;
    o.block_attr_bool = true;
    cases[1] = {o, "max_workgroup_size = b:true"};
    o = {};
    o.block_attr_kind = ROCKE_QWEN3_TOKEN_EMBEDDING_ATTR_FLOAT;
    o.block_attr_float = 2.5;
    cases[2] = {o, "max_workgroup_size = f:2.5"};
    o = {};
    o.block_attr_kind = ROCKE_QWEN3_TOKEN_EMBEDDING_ATTR_STR;
    o.block_attr_str = "64";
    cases[3] = {o, "max_workgroup_size = s:\"64\""};
    for(const Case& c : cases)
    {
        rocke_kernel_def_t* k = rocke_build_qwen3_token_embedding_ex(&b, &spec, "gfx1250", &c.opts);
        char* text = nullptr;
        const bool built
            = k != nullptr && rocke_ir_serialize(k, &text) == ROCKE_OK && text != nullptr;
        ok &= check(built && contains(text, c.expect), c.expect);
        std::free(text);
        rocke_ir_builder_free(&b);
    }
    return ok;
}

bool test_allocation_failures()
{
    bool ok = true;
    const auto spec = rocke_qwen3_token_embedding_spec_default();

    // build: a failed allocation is a refusal (NULL kernel, sticky error), and
    // the builder is still freeable. A build the injection did not hit is whole.
    ok &= sweep_allocation_failures(
        "build",
        true,
        [&]() { return build_for_sweep(spec, "gfx1250"); },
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
                = rocke_qwen3_token_embedding_spec_kernel_name(&spec, name_out, sizeof(name_out));
            disarm();
            return st;
        },
        [&](rocke_status_t st) { return st != ROCKE_OK && name_out[0] == '\0'; },
        [&](rocke_status_t st) {
            return check(st == ROCKE_OK, "kernel_name without a failed allocation");
        });

    // The same over the name storage sized from a 5000-character name.
    static const std::string long_name(5000, 'n');
    auto long_spec = spec;
    long_spec.name = long_name.c_str();
    static char long_out[6000];
    ok &= sweep_allocation_failures(
        "kernel_name long name",
        true,
        [&]() {
            std::memset(long_out, 'x', sizeof(long_out));
            const rocke_status_t st = rocke_qwen3_token_embedding_spec_kernel_name(
                &long_spec, long_out, sizeof(long_out));
            disarm();
            return st;
        },
        [&](rocke_status_t st) { return st != ROCKE_OK && long_out[0] == '\0'; },
        [&](rocke_status_t st) {
            return check(st == ROCKE_OK && std::strlen(long_out) == 5014,
                         "long kernel_name without a failed allocation");
        });
    ok &= sweep_allocation_failures(
        "build long name",
        true,
        [&]() { return build_for_sweep(long_spec, "gfx1250"); },
        [&](rocke_kernel_def_t* k) {
            const bool reported = k == nullptr && !rocke_ir_builder_ok(&g_builder);
            rocke_ir_builder_free(&g_builder);
            return reported;
        },
        [&](rocke_kernel_def_t* k) {
            const bool whole = k != nullptr && rocke_ir_builder_ok(&g_builder);
            rocke_ir_builder_free(&g_builder);
            return check(whole, "long-name build without a failed allocation succeeds");
        });
    // spec_validate on a refusal and arch_supported on an unknown arch: false
    // with a non-empty reason (the text or "out of memory").
    auto bad = spec;
    bad.vec = 3;
    static char reason[1024];
    ok &= sweep_allocation_failures(
        "spec_validate refusal",
        true,
        [&]() {
            reason[0] = '\0';
            const bool v = rocke_qwen3_token_embedding_spec_validate(&bad, reason, sizeof(reason));
            disarm();
            return v;
        },
        [&](bool v) { return !v && reason[0] != '\0'; },
        [&](bool v) {
            return check(!v && std::strcmp(reason, "vec must be 1/2/4/8") == 0,
                         "validate refusal text");
        });
    ok &= sweep_allocation_failures(
        "arch_supported unknown arch",
        true,
        [&]() {
            reason[0] = '\0';
            const bool v
                = rocke_qwen3_token_embedding_arch_supported("gfx000", reason, sizeof(reason));
            disarm();
            return v;
        },
        [&](bool v) { return !v && reason[0] != '\0'; },
        [&](bool v) { return check(!v && std::strlen(reason) > 255, "arch refusal text whole"); });
    ok &= sweep_allocation_failures(
        "arch_supported known arch",
        false,
        [&]() {
            reason[0] = '\0';
            const bool v
                = rocke_qwen3_token_embedding_arch_supported("gfx1250", reason, sizeof(reason));
            disarm();
            return v;
        },
        [&](bool) { return true; },
        [&](bool v) { return check(v, "known arch supported"); });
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
    for(int vec : {0, 1, 2, 3, 4, 8, 16})
        for(int hidden : {0, 1, 7, 8, 64, 2048, 2051, INT_MAX})
            for(const char* dtype : {"bf16", "fp16", "f32"})
                for(const char* arch : {"gfx1250", "gfx942", "gfx000"})
                {
                    rocke_qwen3_token_embedding_spec_t s
                        = rocke_qwen3_token_embedding_spec_default();
                    s.vec = vec;
                    s.hidden = hidden;
                    s.dtype = dtype;
                    rocke_ir_builder_t b;
                    std::memset(&b, 0, sizeof b);
                    rocke_kernel_def_t* k = rocke_build_qwen3_token_embedding_new(&b, &s, arch);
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
        ok &= test_defaults();
        ok &= test_null_arguments();
        ok &= test_refusals_and_limits();
        ok &= test_allocation_failures();
        ok &= test_build_ex();
        ok &= test_no_kernel_with_a_builder_error();
    };
    run_all();
    const long live_before = g_live_allocs;
    run_all();
    ok &= no_leak_since(live_before);
    if(ok)
        std::printf("rocke_qwen3_token_embedding_safety: ok\n");
    return ok ? 0 : 1;
}
