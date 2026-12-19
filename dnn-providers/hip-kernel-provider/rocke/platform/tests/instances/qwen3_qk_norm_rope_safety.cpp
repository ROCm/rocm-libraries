// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * Host-only safety test of the gfx1250 QK-norm + RoPE C++ twin
 * (cpp/instances/gfx1250/qwen3_qk_norm_rope.cpp): every extern "C" entry it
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
#include "rocke/instance_qwen3_qk_norm_rope.h"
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

// A Qwen3 K-sized spec (4 heads): the default spec has no head count.
rocke_qwen3_qk_norm_rope_spec_t make_spec()
{
    auto s = rocke_qwen3_qk_norm_rope_spec_default();
    s.num_heads = 4;
    return s;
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
    const auto s = rocke_qwen3_qk_norm_rope_spec_default();
    ok &= check(s.head_dim == 64 && s.block_size == 64 && s.eps == 1e-06, "default numbers");
    ok &= check(s.dtype != nullptr && std::strcmp(s.dtype, "bf16") == 0, "default dtype");
    ok &= check(s.rope_layout != nullptr && std::strcmp(s.rope_layout, "half") == 0,
                "default rope_layout");
    ok &= check(s.name != nullptr && std::strcmp(s.name, "rocke_gfx1250_qwen3_qk_norm_rope") == 0,
                "default name");
    char reason[256] = {};
    // num_heads has no Python default: the C default (0) is a refusal.
    ok &= check(!rocke_qwen3_qk_norm_rope_spec_validate(&s, reason, sizeof(reason))
                    && std::strcmp(reason, "num_heads must be positive") == 0,
                "default spec has no head count");
    const auto k = make_spec();
    ok &= check(rocke_qwen3_qk_norm_rope_spec_validate(&k, reason, sizeof(reason)),
                "spec with a head count validates");
    ok &= check(rocke_qwen3_qk_norm_rope_arch_supported("gfx1250", reason, sizeof(reason)),
                "gfx1250 supported");
    ok &= check(rocke_qwen3_qk_norm_rope_arch_supported("gfx950", reason, sizeof(reason))
                    && rocke_qwen3_qk_norm_rope_arch_supported("gfx942", reason, sizeof(reason)),
                "the CDNA targets are supported too");
    return ok;
}

bool test_null_arguments()
{
    bool ok = true;
    const auto spec = make_spec();
    char reason[256] = {};
    char name[256] = {};

    // spec_validate: NULL spec is a refusal with a reason; NULL / empty reason
    // buffers are tolerated.
    ok &= check(!rocke_qwen3_qk_norm_rope_spec_validate(nullptr, reason, sizeof(reason))
                    && reason[0] != '\0',
                "validate NULL spec refused with a reason");
    ok &= check(!rocke_qwen3_qk_norm_rope_spec_validate(nullptr, nullptr, 0),
                "validate NULL spec and NULL reason");
    auto bad = spec;
    bad.head_dim = 3;
    ok &= check(!rocke_qwen3_qk_norm_rope_spec_validate(&bad, nullptr, 0),
                "validate refusal with NULL reason");
    reason[0] = '\0';
    ok &= check(!rocke_qwen3_qk_norm_rope_spec_validate(&bad, reason, 4)
                    && std::strlen(reason) == 3,
                "validate cuts a reason to the buffer and terminates it");
    auto null_dtype = spec;
    null_dtype.dtype = nullptr;
    reason[0] = '\0';
    ok &= check(!rocke_qwen3_qk_norm_rope_spec_validate(&null_dtype, reason, sizeof(reason))
                    && std::strcmp(reason, "dtype must be fp16/bf16") == 0,
                "validate NULL dtype refused with the dtype reason");
    auto null_layout = spec;
    null_layout.rope_layout = nullptr;
    reason[0] = '\0';
    ok &= check(!rocke_qwen3_qk_norm_rope_spec_validate(&null_layout, reason, sizeof(reason))
                    && std::strcmp(reason, "rope_layout must be 'half' or 'interleaved'") == 0,
                "validate NULL rope_layout refused with the layout reason");
    // A NULL name is Python's None: valid.
    auto null_name = spec;
    null_name.name = nullptr;
    ok &= check(rocke_qwen3_qk_norm_rope_spec_validate(&null_name, reason, sizeof(reason)),
                "validate NULL name (Python None) accepted");

    // kernel_name.
    ok &= check(rocke_qwen3_qk_norm_rope_spec_kernel_name(nullptr, name, sizeof(name)) != ROCKE_OK,
                "kernel_name NULL spec");
    ok &= check(rocke_qwen3_qk_norm_rope_spec_kernel_name(&spec, nullptr, 0) != ROCKE_OK,
                "kernel_name NULL out");
    ok &= check(rocke_qwen3_qk_norm_rope_spec_kernel_name(&null_dtype, name, sizeof(name))
                    != ROCKE_OK,
                "kernel_name NULL dtype");
    ok &= check(rocke_qwen3_qk_norm_rope_spec_kernel_name(&null_layout, name, sizeof(name))
                    != ROCKE_OK,
                "kernel_name NULL rope_layout");
    ok &= check(rocke_qwen3_qk_norm_rope_spec_kernel_name(&null_name, name, sizeof(name))
                        == ROCKE_OK
                    && std::strcmp(name, "h4_d64_bf16_half") == 0,
                "kernel_name NULL name (Python None) drops the prefix");
    ok &= check(rocke_qwen3_qk_norm_rope_spec_kernel_name(&spec, name, sizeof(name)) == ROCKE_OK
                    && std::strcmp(name, "rocke_gfx1250_qwen3_qk_norm_rope_h4_d64_bf16_half") == 0,
                "kernel_name default");

    // build: NULL builder, NULL spec, NULL strings.
    ok &= check(rocke_build_qwen3_qk_norm_rope_new(nullptr, &spec, "gfx1250") == nullptr,
                "build NULL builder");
    rocke_ir_builder_t b;
    ok &= check_builder_refusal(
        b, rocke_build_qwen3_qk_norm_rope_new(&b, nullptr, "gfx1250"), "build NULL spec");
    ok &= check_builder_refusal(
        b, rocke_build_qwen3_qk_norm_rope_new(&b, &null_dtype, "gfx1250"), "build NULL dtype");
    ok &= check_builder_refusal(
        b, rocke_build_qwen3_qk_norm_rope_new(&b, &null_layout, "gfx1250"), "build NULL layout");
    // NULL arch is the Python default (gfx1250); NULL name is None.
    ok &= build_ok(b, rocke_build_qwen3_qk_norm_rope_new(&b, &spec, nullptr), "build NULL arch");
    ok &= build_ok(
        b, rocke_build_qwen3_qk_norm_rope_new(&b, &null_name, "gfx1250"), "build NULL name");

    // The named build entry (the Python binding's): NULL builder / spec / dtype
    // refused; a NULL arch is the default; a NULL kernel name uses the
    // generated one; a given name is used as it is and no validator runs.
    ok &= check(rocke_build_qwen3_qk_norm_rope_named_new(nullptr, &spec, "gfx1250", "k", nullptr)
                    == nullptr,
                "named build NULL builder");
    ok &= check_builder_refusal(
        b,
        rocke_build_qwen3_qk_norm_rope_named_new(&b, nullptr, "gfx1250", "k", nullptr),
        "named NULL spec");
    ok &= check_builder_refusal(
        b,
        rocke_build_qwen3_qk_norm_rope_named_new(&b, &null_dtype, "gfx1250", "k", nullptr),
        "named NULL dtype");
    ok &= check_builder_refusal(
        b,
        rocke_build_qwen3_qk_norm_rope_named_new(&b, &spec, "gfx000", "k", nullptr),
        "named unknown arch",
        "unknown gfx target 'gfx000'");
    ok &= build_ok(b,
                   rocke_build_qwen3_qk_norm_rope_named_new(&b, &spec, nullptr, nullptr, nullptr),
                   "named NULL arch");
    ok &= build_ok(
        b,
        rocke_build_qwen3_qk_norm_rope_named_new(&b, &spec, "gfx1250", "hTrue_d64", nullptr),
        "named");
    {
        auto odd = spec;
        odd.num_heads = 0; // the validator would refuse it; the named entry does not run it
        ok &= build_ok(
            b,
            rocke_build_qwen3_qk_norm_rope_named_new(&b, &odd, "gfx1250", "h0.5", nullptr),
            "named no validator");
    }
    // A typed block_size attribute is serialized by its type; a NULL string
    // attribute is accepted.
    {
        struct Case
        {
            rocke_qwen3_qk_norm_rope_block_attr_t attr;
            const char* expect;
        };
        const Case cases[] = {
            {{ROCKE_QWEN3_QK_NORM_ROPE_ATTR_INT, 64, 0.0, nullptr}, "max_workgroup_size = i:64"},
            {{ROCKE_QWEN3_QK_NORM_ROPE_ATTR_BOOL, 1, 0.0, nullptr}, "max_workgroup_size = b:true"},
            {{ROCKE_QWEN3_QK_NORM_ROPE_ATTR_BOOL, 0, 0.0, nullptr}, "max_workgroup_size = b:false"},
            {{ROCKE_QWEN3_QK_NORM_ROPE_ATTR_FLOAT, 0, 4.0, nullptr}, "max_workgroup_size = f:4.0"},
            {{ROCKE_QWEN3_QK_NORM_ROPE_ATTR_STR, 0, 0.0, "64"}, "max_workgroup_size = s:\"64\""},
        };
        for(const Case& c : cases)
        {
            rocke_kernel_def_t* k = rocke_build_qwen3_qk_norm_rope_named_new(
                &b, &spec, "gfx1250", "typed_attr", &c.attr);
            char* text = nullptr;
            const bool built = k != nullptr && rocke_ir_builder_ok(&b)
                               && rocke_ir_serialize(k, &text) == ROCKE_OK && text != nullptr;
            ok &= check(built && contains(text, c.expect), c.expect);
            std::free(text);
            rocke_ir_builder_free(&b);
        }
        const rocke_qwen3_qk_norm_rope_block_attr_t null_str
            = {ROCKE_QWEN3_QK_NORM_ROPE_ATTR_STR, 0, 0.0, nullptr};
        ok &= build_ok(
            b,
            rocke_build_qwen3_qk_norm_rope_named_new(&b, &spec, "gfx1250", "typed_attr", &null_str),
            "named NULL string attr");
    }

    // grid: NULL spec, NULL out.
    int out[3] = {-1, -1, -1};
    ok &= check(!rocke_qwen3_qk_norm_rope_grid(4, nullptr, out), "grid NULL spec");
    ok &= check(!rocke_qwen3_qk_norm_rope_grid(4, &spec, nullptr), "grid NULL out");
    ok &= check(rocke_qwen3_qk_norm_rope_grid(32, &spec, out) && out[0] == 2 && out[1] == 1
                    && out[2] == 1,
                "grid default");

    // arch_supported: NULL arch is the default; NULL / empty reason tolerated.
    ok &= check(rocke_qwen3_qk_norm_rope_arch_supported(nullptr, reason, sizeof(reason)),
                "arch_supported NULL arch");
    ok &= check(!rocke_qwen3_qk_norm_rope_arch_supported("gfx000", nullptr, 0),
                "arch_supported unknown arch with NULL reason");
    reason[0] = '\0';
    ok &= check(!rocke_qwen3_qk_norm_rope_arch_supported("gfx000", reason, sizeof(reason))
                    && contains(reason, "unknown gfx target 'gfx000'"),
                "arch_supported unknown arch reason");
    return ok;
}

bool test_refusals_and_limits()
{
    bool ok = true;
    const auto spec = make_spec();
    char reason[1024] = {};
    rocke_ir_builder_t b;

    // The spec validator's four reasons, in its order.
    auto s = spec;
    s.dtype = "f32";
    s.head_dim = 63;
    s.num_heads = 0;
    s.rope_layout = "x";
    ok &= check(!rocke_qwen3_qk_norm_rope_spec_validate(&s, reason, sizeof(reason))
                    && std::strcmp(reason, "dtype must be fp16/bf16") == 0,
                "dtype checked first");
    s.dtype = "bf16";
    ok &= check(!rocke_qwen3_qk_norm_rope_spec_validate(&s, reason, sizeof(reason))
                    && std::strcmp(reason, "head_dim must be positive and even") == 0,
                "head_dim checked before num_heads");
    s.head_dim = 64;
    ok &= check(!rocke_qwen3_qk_norm_rope_spec_validate(&s, reason, sizeof(reason))
                    && std::strcmp(reason, "num_heads must be positive") == 0,
                "num_heads checked before rope_layout");
    s.num_heads = 4;
    ok &= check(!rocke_qwen3_qk_norm_rope_spec_validate(&s, reason, sizeof(reason))
                    && std::strcmp(reason, "rope_layout must be 'half' or 'interleaved'") == 0,
                "rope_layout checked last");
    for(int head_dim : {0, -64, 63, 1, INT_MAX, INT_MIN})
    {
        s = spec;
        s.head_dim = head_dim;
        ok &= check(!rocke_qwen3_qk_norm_rope_spec_validate(&s, reason, sizeof(reason))
                        && std::strcmp(reason, "head_dim must be positive and even") == 0,
                    "head_dim refused");
        ok &= check_builder_refusal(b,
                                    rocke_build_qwen3_qk_norm_rope_new(&b, &s, "gfx1250"),
                                    "build refuses bad head_dim",
                                    "head_dim must be positive and even");
    }
    for(int num_heads : {0, -4, INT_MIN})
    {
        s = spec;
        s.num_heads = num_heads;
        ok &= check(!rocke_qwen3_qk_norm_rope_spec_validate(&s, reason, sizeof(reason))
                        && std::strcmp(reason, "num_heads must be positive") == 0,
                    "num_heads refused");
        ok &= check_builder_refusal(b,
                                    rocke_build_qwen3_qk_norm_rope_new(&b, &s, "gfx1250"),
                                    "build refuses bad num_heads",
                                    "num_heads must be positive");
    }
    for(const char* dtype : {"f32", "BF16", "fp16\n", "", "bf16 "})
    {
        s = spec;
        s.dtype = dtype;
        ok &= check(!rocke_qwen3_qk_norm_rope_spec_validate(&s, reason, sizeof(reason))
                        && std::strcmp(reason, "dtype must be fp16/bf16") == 0,
                    "dtype refused");
    }
    for(const char* layout : {"neox", "half\n", "", "Half"})
    {
        s = spec;
        s.rope_layout = layout;
        ok &= check(!rocke_qwen3_qk_norm_rope_spec_validate(&s, reason, sizeof(reason))
                        && std::strcmp(reason, "rope_layout must be 'half' or 'interleaved'") == 0,
                    "rope_layout refused");
    }

    // The builder's own refusal: an unknown arch, with the reason carried
    // whole (longer than the builder's 256-byte error record) by arch_supported.
    ok &= check_builder_refusal(b,
                                rocke_build_qwen3_qk_norm_rope_new(&b, &spec, "gfx000"),
                                "unknown arch build",
                                "unknown gfx target 'gfx000'");
    ok &= check(!rocke_qwen3_qk_norm_rope_arch_supported("gfx000", reason, sizeof(reason))
                    && std::strlen(reason) > 255 && reason[std::strlen(reason) - 1] == '"',
                "unknown arch reason carried whole");
    ok &= check(!rocke_qwen3_qk_norm_rope_arch_supported("", reason, sizeof(reason))
                    && contains(reason, "unknown gfx target ''"),
                "empty arch is unknown, not the default");

    // The grid: a block of 0 is Python's ZeroDivisionError; a component beyond
    // a C int is refused, never wrapped.
    int out[3] = {0, 0, 0};
    s = spec;
    s.block_size = 0;
    ok &= check(!rocke_qwen3_qk_norm_rope_grid(4, &s, out), "grid block_size 0 refused");
    s = spec;
    s.num_heads = 32;
    s.block_size = 1; // INT_MAX tokens x 32 heads: one block per row
    ok &= check(!rocke_qwen3_qk_norm_rope_grid(INT_MAX, &s, out),
                "grid beyond a C int refused, never wrapped");
    s.block_size = 64;
    ok &= check(rocke_qwen3_qk_norm_rope_grid(INT_MAX, &s, out) && out[0] == 1073741824,
                "grid with a large token count");
    ok &= check(rocke_qwen3_qk_norm_rope_grid(0, &s, out) && out[0] == 0, "grid 0 tokens");
    s.block_size = 1;
    ok &= check(rocke_qwen3_qk_norm_rope_grid(1, &s, out) && out[0] == 32, "grid block 1");
    s.block_size = -1; // Python floor-divides by a negative block as well
    ok &= check(rocke_qwen3_qk_norm_rope_grid(2, &s, out) && out[0] == -62 && out[1] == 1,
                "grid negative block follows Python's floor division");

    // Output buffers: undersized fails with ROCKE_ERR_VALUE, never truncates.
    char tiny[8];
    std::memset(tiny, 'x', sizeof(tiny));
    ok &= check(rocke_qwen3_qk_norm_rope_spec_kernel_name(&spec, tiny, sizeof(tiny))
                        == ROCKE_ERR_VALUE
                    && tiny[0] == '\0',
                "kernel_name undersized buffer");
    ok &= check(rocke_qwen3_qk_norm_rope_spec_kernel_name(&spec, tiny, 0) == ROCKE_ERR_VALUE,
                "kernel_name empty buffer");
    char exact[96];
    const size_t n = std::strlen("rocke_gfx1250_qwen3_qk_norm_rope_h4_d64_bf16_half");
    ok &= check(rocke_qwen3_qk_norm_rope_spec_kernel_name(&spec, exact, n + 1) == ROCKE_OK,
                "kernel_name exact fit");
    ok &= check(rocke_qwen3_qk_norm_rope_spec_kernel_name(&spec, exact, n) == ROCKE_ERR_VALUE,
                "kernel_name one byte short");

    // A prefix of any length is kept whole (Python builds any name): the
    // twin's name buffer follows the name.
    const std::string huge(3000, 'n');
    s = spec;
    s.name = huge.c_str();
    static char big[8192];
    ok &= check(rocke_qwen3_qk_norm_rope_spec_kernel_name(&s, big, sizeof(big)) == ROCKE_OK
                    && std::strlen(big) == 3000 + std::strlen("_h4_d64_bf16_half"),
                "kernel_name long prefix");
    ok &= build_ok(b, rocke_build_qwen3_qk_norm_rope_new(&b, &s, "gfx1250"), "long name build");
    // A control character stays in the name.
    s.name = "q\nk";
    ok &= check(rocke_qwen3_qk_norm_rope_spec_kernel_name(&s, big, sizeof(big)) == ROCKE_OK
                    && std::strcmp(big, "q\nk_h4_d64_bf16_half") == 0,
                "kernel_name keeps a control character");

    // The valid builds, every dtype spelling and both layouts.
    for(const char* dtype : {"bf16", "fp16", "f16"})
        for(const char* layout : {"half", "interleaved"})
        {
            s = spec;
            s.dtype = dtype;
            s.rope_layout = layout;
            ok &= build_ok(b, rocke_build_qwen3_qk_norm_rope_new(&b, &s, "gfx1250"), "valid");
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

rocke_kernel_def_t* build_for_sweep(const rocke_qwen3_qk_norm_rope_spec_t& spec, const char* arch)
{
    std::memset(&g_builder, 0, sizeof(g_builder));
    rocke_kernel_def_t* k = rocke_build_qwen3_qk_norm_rope_new(&g_builder, &spec, arch);
    disarm();
    return k;
}

bool test_allocation_failures()
{
    bool ok = true;
    // The smallest row keeps the sweep (one build per allocation point) short.
    auto spec = make_spec();
    spec.num_heads = 1;
    spec.head_dim = 2;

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

    // The named entry: the same, with the caller's kernel name.
    ok &= sweep_allocation_failures(
        "named build",
        true,
        [&]() {
            std::memset(&g_builder, 0, sizeof(g_builder));
            rocke_kernel_def_t* k = rocke_build_qwen3_qk_norm_rope_named_new(
                &g_builder, &spec, "gfx1250", "hTrue_d2", nullptr);
            disarm();
            return k;
        },
        [&](rocke_kernel_def_t* k) {
            const bool reported = k == nullptr && !rocke_ir_builder_ok(&g_builder);
            rocke_ir_builder_free(&g_builder);
            return reported;
        },
        [&](rocke_kernel_def_t* k) {
            const bool whole = k != nullptr && rocke_ir_builder_ok(&g_builder);
            rocke_ir_builder_free(&g_builder);
            return check(whole, "named build without a failed allocation succeeds");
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
                = rocke_qwen3_qk_norm_rope_spec_kernel_name(&spec, name_out, sizeof(name_out));
            disarm();
            return st;
        },
        [&](rocke_status_t st) { return st != ROCKE_OK && name_out[0] == '\0'; },
        [&](rocke_status_t st) {
            return check(st == ROCKE_OK, "kernel_name without a failed allocation");
        });

    // spec_validate on a refusal and arch_supported on an unknown arch: false
    // with a non-empty reason (the text or "out of memory").
    auto bad = spec;
    bad.head_dim = 3;
    static char reason[1024];
    ok &= sweep_allocation_failures(
        "spec_validate refusal",
        true,
        [&]() {
            reason[0] = '\0';
            const bool v = rocke_qwen3_qk_norm_rope_spec_validate(&bad, reason, sizeof(reason));
            disarm();
            return v;
        },
        [&](bool v) { return !v && reason[0] != '\0'; },
        [&](bool v) {
            return check(!v && std::strcmp(reason, "head_dim must be positive and even") == 0,
                         "validate refusal text");
        });
    ok &= sweep_allocation_failures(
        "arch_supported unknown arch",
        true,
        [&]() {
            reason[0] = '\0';
            const bool v
                = rocke_qwen3_qk_norm_rope_arch_supported("gfx000", reason, sizeof(reason));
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
                = rocke_qwen3_qk_norm_rope_arch_supported("gfx1250", reason, sizeof(reason));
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
    for(int heads : {-4, 0, 1, 4, 32})
        for(int head_dim : {-2, 0, 1, 2, 62, 64, 96, 128, 129})
            for(int bs : {0, 1, 32, 64, 96, 1024})
                for(const char* layout : {"half", "interleaved", "neox"})
                {
                    rocke_qwen3_qk_norm_rope_spec_t s = rocke_qwen3_qk_norm_rope_spec_default();
                    s.num_heads = heads;
                    s.head_dim = head_dim;
                    s.block_size = bs;
                    s.rope_layout = layout;
                    rocke_ir_builder_t b;
                    std::memset(&b, 0, sizeof b);
                    rocke_kernel_def_t* k = rocke_build_qwen3_qk_norm_rope_new(&b, &s, "gfx1250");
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
        ok &= test_no_kernel_with_a_builder_error();
    };
    run_all();
    const long live_before = g_live_allocs;
    run_all();
    ok &= no_leak_since(live_before);
    if(ok)
        std::printf("rocke_qwen3_qk_norm_rope_safety: ok\n");
    return ok ? 0 : 1;
}
