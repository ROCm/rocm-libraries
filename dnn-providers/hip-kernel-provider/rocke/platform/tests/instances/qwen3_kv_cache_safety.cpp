// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * Host-only safety test of the gfx1250 Qwen3 KV-cache C++ twin
 * (cpp/instances/gfx1250/qwen3_kv_cache.cpp), both builders (the dequant smoke
 * kernel and the append + RoPE kernel): every extern "C" entry it exports must
 * refuse a NULL argument, a spec the Python would refuse and an undersized
 * output buffer without crashing and without letting a C++ exception cross the
 * C boundary, and must report an allocation failure as a failure (never as a
 * half-built result).
 *
 * Allocation failure is injected by failing the Nth allocation of the call
 * (malloc on glibc, which also covers std::string / std::vector through
 * operator new and the builder's arena; operator new elsewhere), for N = 1, 2,
 * ... until the call completes without reaching the Nth allocation.
 */
#include "rocke/instance_qwen3_kv_cache.h"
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

rocke_qwen3_kv_cache_dequant_spec_t dequant_spec()
{
    auto s = rocke_qwen3_kv_cache_dequant_spec_default();
    s.kv_storage_dtype = "fp8e4m3";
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

// The plan of the default append spec, as the generated entry derives it.
rocke_qwen3_kv_cache_append_rope_plan_t default_plan()
{
    rocke_qwen3_kv_cache_append_rope_plan_t p{};
    p.kernel_name = "planned_append";
    p.block_size = 16;
    p.num_kv_heads = 4;
    p.head_dim = 64;
    p.half_head_dim = 32;
    p.stride_0 = 16 * 4 * 64;
    p.stride_1 = 4 * 64;
    p.bf16_branch = true;
    p.quant_dtype = "bf16";
    p.not_bf16 = false;
    return p;
}

bool test_defaults()
{
    bool ok = true;
    char reason[256] = {};

    const auto d = rocke_qwen3_kv_cache_dequant_spec_default();
    ok &= check(d.output_dtype != nullptr && std::strcmp(d.output_dtype, "bf16") == 0
                    && d.head_dim == 64,
                "dequant default numbers");
    ok &= check(d.name != nullptr && std::strcmp(d.name, "rocke_gfx1250_qwen3_kv_dequant") == 0,
                "dequant default name");
    // kv_storage_dtype has no Python default: the C default (NULL) is a refusal.
    ok &= check(!rocke_qwen3_kv_cache_dequant_spec_validate(&d, reason, sizeof(reason))
                    && std::strcmp(reason, "kv_storage_dtype must be 'fp8e4m3' or 'bf8e5m2'") == 0,
                "default dequant spec has no storage dtype");
    const auto dq = dequant_spec();
    ok &= check(rocke_qwen3_kv_cache_dequant_spec_validate(&dq, reason, sizeof(reason)),
                "dequant spec with a storage dtype validates");

    const auto a = rocke_qwen3_kv_cache_append_rope_spec_default();
    ok &= check(a.input_dtype != nullptr && std::strcmp(a.input_dtype, "bf16") == 0
                    && a.kv_storage_dtype != nullptr && std::strcmp(a.kv_storage_dtype, "bf16") == 0
                    && a.head_dim == 64 && a.block_size == 16 && a.num_kv_heads == 4 && a.use_rope,
                "append default numbers");
    ok &= check(a.name != nullptr && std::strcmp(a.name, "rocke_gfx1250_qwen3_kv_append_rope") == 0,
                "append default name");
    ok &= check(rocke_qwen3_kv_cache_append_rope_spec_validate(&a, reason, sizeof(reason)),
                "default append spec validates");

    ok &= check(rocke_qwen3_kv_cache_arch_supported("gfx1250", reason, sizeof(reason)),
                "gfx1250 supported");
    ok &= check(
        !rocke_qwen3_kv_cache_arch_supported("gfx950", reason, sizeof(reason))
            && std::strcmp(reason, "Qwen3 gfx1250 KV kernels require arch='gfx1250', got 'gfx950'")
                   == 0,
        "a known foreign arch is refused with Python's text");
    return ok;
}

bool test_null_arguments()
{
    bool ok = true;
    const auto dq = dequant_spec();
    const auto ap = rocke_qwen3_kv_cache_append_rope_spec_default();
    char reason[256] = {};
    char name[256] = {};
    rocke_ir_builder_t b;

    // spec_validate: NULL spec is a refusal with a reason; NULL / empty reason
    // buffers are tolerated; a reason is cut to the buffer and terminated.
    ok &= check(!rocke_qwen3_kv_cache_dequant_spec_validate(nullptr, reason, sizeof(reason))
                    && reason[0] != '\0',
                "dequant validate NULL spec refused with a reason");
    ok &= check(!rocke_qwen3_kv_cache_append_rope_spec_validate(nullptr, reason, sizeof(reason))
                    && reason[0] != '\0',
                "append validate NULL spec refused with a reason");
    ok &= check(!rocke_qwen3_kv_cache_dequant_spec_validate(nullptr, nullptr, 0)
                    && !rocke_qwen3_kv_cache_append_rope_spec_validate(nullptr, nullptr, 0),
                "validate NULL spec and NULL reason");
    auto bad_dq = dq;
    bad_dq.head_dim = 32;
    ok &= check(!rocke_qwen3_kv_cache_dequant_spec_validate(&bad_dq, nullptr, 0),
                "validate refusal with NULL reason");
    reason[0] = '\0';
    ok &= check(!rocke_qwen3_kv_cache_dequant_spec_validate(&bad_dq, reason, 4)
                    && std::strlen(reason) == 3,
                "validate cuts a reason to the buffer and terminates it");
    auto null_out = dq;
    null_out.output_dtype = nullptr;
    reason[0] = '\0';
    ok &= check(!rocke_qwen3_kv_cache_dequant_spec_validate(&null_out, reason, sizeof(reason))
                    && std::strcmp(reason, "output_dtype must be 'fp16' or 'bf16'") == 0,
                "validate NULL output_dtype refused with its reason");
    auto null_in = ap;
    null_in.input_dtype = nullptr;
    reason[0] = '\0';
    ok &= check(!rocke_qwen3_kv_cache_append_rope_spec_validate(&null_in, reason, sizeof(reason))
                    && std::strcmp(reason, "input_dtype must be 'fp16' or 'bf16'") == 0,
                "validate NULL input_dtype refused with its reason");
    auto null_kv = ap;
    null_kv.kv_storage_dtype = nullptr;
    reason[0] = '\0';
    ok &= check(!rocke_qwen3_kv_cache_append_rope_spec_validate(&null_kv, reason, sizeof(reason))
                    && std::strcmp(reason, "kv_storage_dtype must be bf16/fp8e4m3/bf8e5m2") == 0,
                "validate NULL kv_storage_dtype refused with its reason");
    // A NULL name is Python's None: valid, and dropped from the kernel name.
    auto null_name_dq = dq;
    null_name_dq.name = nullptr;
    auto null_name_ap = ap;
    null_name_ap.name = nullptr;
    ok &= check(rocke_qwen3_kv_cache_dequant_spec_validate(&null_name_dq, reason, sizeof(reason))
                    && rocke_qwen3_kv_cache_append_rope_spec_validate(
                        &null_name_ap, reason, sizeof(reason)),
                "validate NULL name (Python None) accepted");

    // kernel_name.
    ok &= check(
        rocke_qwen3_kv_cache_dequant_spec_kernel_name(nullptr, name, sizeof(name)) != ROCKE_OK
            && rocke_qwen3_kv_cache_append_rope_spec_kernel_name(nullptr, name, sizeof(name))
                   != ROCKE_OK,
        "kernel_name NULL spec");
    ok &= check(rocke_qwen3_kv_cache_dequant_spec_kernel_name(&dq, nullptr, 0) != ROCKE_OK
                    && rocke_qwen3_kv_cache_append_rope_spec_kernel_name(&ap, nullptr, 0)
                           != ROCKE_OK,
                "kernel_name NULL out");
    const auto empty_dq = rocke_qwen3_kv_cache_dequant_spec_default();
    ok &= check(rocke_qwen3_kv_cache_dequant_spec_kernel_name(&empty_dq, name, sizeof(name))
                    != ROCKE_OK,
                "kernel_name NULL kv_storage_dtype");
    ok &= check(rocke_qwen3_kv_cache_dequant_spec_kernel_name(&null_out, name, sizeof(name))
                    != ROCKE_OK,
                "kernel_name NULL output_dtype");
    ok &= check(rocke_qwen3_kv_cache_append_rope_spec_kernel_name(&null_in, name, sizeof(name))
                    != ROCKE_OK,
                "kernel_name NULL input_dtype");
    ok &= check(rocke_qwen3_kv_cache_dequant_spec_kernel_name(&null_name_dq, name, sizeof(name))
                        == ROCKE_OK
                    && std::strcmp(name, "d64_fp8e4m3_bf16") == 0,
                "dequant kernel_name NULL name drops the prefix");
    ok &= check(rocke_qwen3_kv_cache_append_rope_spec_kernel_name(&null_name_ap, name, sizeof(name))
                        == ROCKE_OK
                    && std::strcmp(name, "d64_b16_kvh4_bf16_kvbf16_rope") == 0,
                "append kernel_name NULL name drops the prefix");
    ok &= check(rocke_qwen3_kv_cache_dequant_spec_kernel_name(&dq, name, sizeof(name)) == ROCKE_OK
                    && std::strcmp(name, "rocke_gfx1250_qwen3_kv_dequant_d64_fp8e4m3_bf16") == 0,
                "dequant kernel_name default");
    ok &= check(
        rocke_qwen3_kv_cache_append_rope_spec_kernel_name(&ap, name, sizeof(name)) == ROCKE_OK
            && std::strcmp(name, "rocke_gfx1250_qwen3_kv_append_rope_d64_b16_kvh4_bf16_kvbf16_rope")
                   == 0,
        "append kernel_name default");

    // build: NULL builder, NULL spec, NULL strings.
    ok &= check(rocke_build_qwen3_kv_dequant_smoke_new(nullptr, &dq, "gfx1250") == nullptr
                    && rocke_build_qwen3_kv_append_rope_new(nullptr, &ap, "gfx1250") == nullptr,
                "build NULL builder");
    ok &= check_builder_refusal(
        b, rocke_build_qwen3_kv_dequant_smoke_new(&b, nullptr, "gfx1250"), "dequant NULL spec");
    ok &= check_builder_refusal(
        b, rocke_build_qwen3_kv_append_rope_new(&b, nullptr, "gfx1250"), "append NULL spec");
    ok &= check_builder_refusal(b,
                                rocke_build_qwen3_kv_dequant_smoke_new(&b, &empty_dq, "gfx1250"),
                                "dequant NULL kv_storage_dtype");
    ok &= check_builder_refusal(b,
                                rocke_build_qwen3_kv_dequant_smoke_new(&b, &null_out, "gfx1250"),
                                "dequant NULL output_dtype");
    ok &= check_builder_refusal(b,
                                rocke_build_qwen3_kv_append_rope_new(&b, &null_in, "gfx1250"),
                                "append NULL input_dtype");
    ok &= check_builder_refusal(b,
                                rocke_build_qwen3_kv_append_rope_new(&b, &null_kv, "gfx1250"),
                                "append NULL kv_storage_dtype");
    // NULL arch is the Python default (gfx1250); NULL name is None.
    ok &= build_ok(
        b, rocke_build_qwen3_kv_dequant_smoke_new(&b, &dq, nullptr), "dequant NULL arch");
    ok &= build_ok(b, rocke_build_qwen3_kv_append_rope_new(&b, &ap, nullptr), "append NULL arch");
    ok &= build_ok(b,
                   rocke_build_qwen3_kv_dequant_smoke_new(&b, &null_name_dq, "gfx1250"),
                   "dequant NULL name");
    ok &= build_ok(
        b, rocke_build_qwen3_kv_append_rope_new(&b, &null_name_ap, "gfx1250"), "append NULL name");

    // The planned entries (the Python binding's): NULL builder / spec / plan /
    // dtype strings are refused; a NULL arch is the default; a NULL kernel
    // name uses the generated one.
    const rocke_qwen3_kv_cache_dequant_plan_t dplan = {"planned_dequant", true};
    auto aplan = default_plan();
    ok &= check(rocke_build_qwen3_kv_dequant_smoke_planned_new(nullptr, &dq, "gfx1250", &dplan)
                        == nullptr
                    && rocke_build_qwen3_kv_append_rope_planned_new(nullptr, &ap, "gfx1250", &aplan)
                           == nullptr,
                "planned NULL builder");
    ok &= check_builder_refusal(
        b,
        rocke_build_qwen3_kv_dequant_smoke_planned_new(&b, nullptr, "gfx1250", &dplan),
        "planned dequant NULL spec");
    ok &= check_builder_refusal(
        b,
        rocke_build_qwen3_kv_dequant_smoke_planned_new(&b, &dq, "gfx1250", nullptr),
        "planned dequant NULL plan");
    ok &= check_builder_refusal(
        b,
        rocke_build_qwen3_kv_dequant_smoke_planned_new(&b, &empty_dq, "gfx1250", &dplan),
        "planned dequant NULL kv_storage_dtype");
    ok &= check_builder_refusal(
        b,
        rocke_build_qwen3_kv_dequant_smoke_planned_new(&b, &null_out, "gfx1250", &dplan),
        "planned dequant NULL output_dtype");
    ok &= check_builder_refusal(
        b,
        rocke_build_qwen3_kv_append_rope_planned_new(&b, nullptr, "gfx1250", &aplan),
        "planned append NULL spec");
    ok &= check_builder_refusal(
        b,
        rocke_build_qwen3_kv_append_rope_planned_new(&b, &ap, "gfx1250", nullptr),
        "planned append NULL plan");
    ok &= check_builder_refusal(
        b,
        rocke_build_qwen3_kv_append_rope_planned_new(&b, &null_in, "gfx1250", &aplan),
        "planned append NULL input_dtype");
    ok &= check_builder_refusal(
        b,
        rocke_build_qwen3_kv_append_rope_planned_new(&b, &null_kv, "gfx1250", &aplan),
        "planned append NULL kv_storage_dtype");
    {
        auto no_quant = aplan;
        no_quant.quant_dtype = nullptr;
        ok &= check_builder_refusal(
            b,
            rocke_build_qwen3_kv_append_rope_planned_new(&b, &ap, "gfx1250", &no_quant),
            "planned append NULL quant_dtype");
    }
    ok &= check_builder_refusal(
        b,
        rocke_build_qwen3_kv_dequant_smoke_planned_new(&b, &dq, "gfx000", &dplan),
        "planned dequant unknown arch",
        "unknown gfx target 'gfx000'");
    ok &= check_builder_refusal(
        b,
        rocke_build_qwen3_kv_append_rope_planned_new(&b, &ap, "gfx000", &aplan),
        "planned append unknown arch",
        "unknown gfx target 'gfx000'");
    ok &= build_ok(b,
                   rocke_build_qwen3_kv_dequant_smoke_planned_new(&b, &dq, nullptr, &dplan),
                   "planned dequant NULL arch");
    ok &= build_ok(b,
                   rocke_build_qwen3_kv_append_rope_planned_new(&b, &ap, nullptr, &aplan),
                   "planned append NULL arch");
    {
        auto no_name = aplan;
        no_name.kernel_name = nullptr; // the generated name
        ok &= build_ok(b,
                       rocke_build_qwen3_kv_append_rope_planned_new(&b, &ap, "gfx1250", &no_name),
                       "planned append NULL kernel name");
        const rocke_qwen3_kv_cache_dequant_plan_t no_dq_name = {nullptr, true};
        ok &= build_ok(
            b,
            rocke_build_qwen3_kv_dequant_smoke_planned_new(&b, &dq, "gfx1250", &no_dq_name),
            "planned dequant NULL kernel name");
    }

    // arch_supported: NULL arch is the default; NULL / empty reason tolerated.
    ok &= check(rocke_qwen3_kv_cache_arch_supported(nullptr, reason, sizeof(reason)),
                "arch_supported NULL arch");
    ok &= check(!rocke_qwen3_kv_cache_arch_supported("gfx000", nullptr, 0),
                "arch_supported unknown arch with NULL reason");
    reason[0] = '\0';
    ok &= check(!rocke_qwen3_kv_cache_arch_supported("gfx000", reason, sizeof(reason))
                    && contains(reason, "unknown gfx target 'gfx000'"),
                "arch_supported unknown arch reason");
    return ok;
}

bool test_refusals_and_limits()
{
    bool ok = true;
    char reason[1024] = {};
    rocke_ir_builder_t b;

    // The dequant validator's three reasons, in its order.
    auto d = rocke_qwen3_kv_cache_dequant_spec_default();
    d.kv_storage_dtype = "x";
    d.output_dtype = "y";
    d.head_dim = 1;
    ok &= check(!rocke_qwen3_kv_cache_dequant_spec_validate(&d, reason, sizeof(reason))
                    && std::strcmp(reason, "kv_storage_dtype must be 'fp8e4m3' or 'bf8e5m2'") == 0,
                "dequant kv_storage_dtype checked first");
    d.kv_storage_dtype = "bf8e5m2";
    ok &= check(!rocke_qwen3_kv_cache_dequant_spec_validate(&d, reason, sizeof(reason))
                    && std::strcmp(reason, "output_dtype must be 'fp16' or 'bf16'") == 0,
                "dequant output_dtype checked before head_dim");
    d.output_dtype = "fp16";
    ok &= check(!rocke_qwen3_kv_cache_dequant_spec_validate(&d, reason, sizeof(reason))
                    && std::strcmp(reason, "Qwen3-30B-A3B head_dim must be 64") == 0,
                "dequant head_dim checked last");
    for(const char* kv : {"fp16", "bf16", "fp8e4m3\n", "", "FP8E4M3", "bf8e5m2 "})
    {
        d = dequant_spec();
        d.kv_storage_dtype = kv;
        ok &= check(!rocke_qwen3_kv_cache_dequant_spec_validate(&d, reason, sizeof(reason))
                        && std::strcmp(reason, "kv_storage_dtype must be 'fp8e4m3' or 'bf8e5m2'")
                               == 0,
                    "dequant kv_storage_dtype refused");
        ok &= check_builder_refusal(b,
                                    rocke_build_qwen3_kv_dequant_smoke_new(&b, &d, "gfx1250"),
                                    "dequant build refuses a bad storage dtype",
                                    "kv_storage_dtype must be");
    }
    for(int head_dim : {0, 1, 63, 65, 128, -64, INT_MAX, INT_MIN})
    {
        d = dequant_spec();
        d.head_dim = head_dim;
        ok &= check(!rocke_qwen3_kv_cache_dequant_spec_validate(&d, reason, sizeof(reason))
                        && std::strcmp(reason, "Qwen3-30B-A3B head_dim must be 64") == 0,
                    "dequant head_dim refused");
    }

    // The append validator, in its order.
    auto a = rocke_qwen3_kv_cache_append_rope_spec_default();
    a.input_dtype = "x";
    a.kv_storage_dtype = "y";
    a.head_dim = 1;
    ok &= check(!rocke_qwen3_kv_cache_append_rope_spec_validate(&a, reason, sizeof(reason))
                    && std::strcmp(reason, "input_dtype must be 'fp16' or 'bf16'") == 0,
                "append input_dtype checked first");
    a.input_dtype = "fp16";
    ok &= check(!rocke_qwen3_kv_cache_append_rope_spec_validate(&a, reason, sizeof(reason))
                    && std::strcmp(reason, "kv_storage_dtype must be bf16/fp8e4m3/bf8e5m2") == 0,
                "append kv_storage_dtype checked before the sizes");
    a.kv_storage_dtype = "bf8e5m2";
    ok &= check(!rocke_qwen3_kv_cache_append_rope_spec_validate(&a, reason, sizeof(reason))
                    && std::strcmp(reason, "Qwen3-30B-A3B KV scaffold is fixed at d64 block16")
                           == 0,
                "append head_dim and block_size checked last");
    for(const char* in : {"f16", "fp32", "fp16\n", "", "BF16"})
    {
        a = rocke_qwen3_kv_cache_append_rope_spec_default();
        a.input_dtype = in;
        ok &= check(!rocke_qwen3_kv_cache_append_rope_spec_validate(&a, reason, sizeof(reason))
                        && std::strcmp(reason, "input_dtype must be 'fp16' or 'bf16'") == 0,
                    "append input_dtype refused");
    }
    for(int block_size : {0, 1, 15, 17, 32, INT_MAX, INT_MIN})
    {
        a = rocke_qwen3_kv_cache_append_rope_spec_default();
        a.block_size = block_size;
        ok &= check(!rocke_qwen3_kv_cache_append_rope_spec_validate(&a, reason, sizeof(reason))
                        && std::strcmp(reason, "Qwen3-30B-A3B KV scaffold is fixed at d64 block16")
                               == 0,
                    "append block_size refused");
        ok &= check_builder_refusal(b,
                                    rocke_build_qwen3_kv_append_rope_new(&b, &a, "gfx1250"),
                                    "append build refuses a bad block_size",
                                    "fixed at d64 block16");
    }
    // num_kv_heads and use_rope have no validator: any value builds.
    for(int heads : {0, -3, 1, 8, 1 << 20})
    {
        a = rocke_qwen3_kv_cache_append_rope_spec_default();
        a.num_kv_heads = heads;
        ok &= build_ok(b, rocke_build_qwen3_kv_append_rope_new(&b, &a, "gfx1250"), "heads");
    }

    // The builder's own refusal: a foreign or unknown arch, with the reason
    // carried whole (longer than the builder's 256-byte error record) by
    // arch_supported.
    const auto dq = dequant_spec();
    const auto ap = rocke_qwen3_kv_cache_append_rope_spec_default();
    ok &= check_builder_refusal(b,
                                rocke_build_qwen3_kv_dequant_smoke_new(&b, &dq, "gfx950"),
                                "foreign arch dequant build",
                                "require arch='gfx1250', got 'gfx950'");
    ok &= check_builder_refusal(b,
                                rocke_build_qwen3_kv_append_rope_new(&b, &ap, "gfx1151"),
                                "foreign arch append build",
                                "require arch='gfx1250', got 'gfx1151'");
    ok &= check_builder_refusal(b,
                                rocke_build_qwen3_kv_append_rope_new(&b, &ap, "gfx000"),
                                "unknown arch build",
                                "unknown gfx target 'gfx000'");
    ok &= check(!rocke_qwen3_kv_cache_arch_supported("gfx000", reason, sizeof(reason))
                    && std::strlen(reason) > 255 && reason[std::strlen(reason) - 1] == '"',
                "unknown arch reason carried whole");
    ok &= check(!rocke_qwen3_kv_cache_arch_supported("", reason, sizeof(reason))
                    && contains(reason, "unknown gfx target ''"),
                "empty arch is unknown, not the default");
    {
        // An arch of any length: the reason embeds it twice, the caller sizes
        // the buffer from it.
        const std::string arch(5000, 'g');
        std::vector<char> big(8 * arch.size() + 8192, '\0');
        ok &= check(!rocke_qwen3_kv_cache_arch_supported(arch.c_str(), big.data(), big.size())
                        && std::strlen(big.data()) > arch.size()
                        && big[std::strlen(big.data()) - 1] == '"',
                    "a long unknown arch reason is carried whole");
    }

    // The planned entries run no dtype validator (it ran on the caller's field
    // objects): they build the dtype names they are given, and refuse a name
    // `_dtype_ir` does not know.
    {
        const auto plan = default_plan();
        ok &= build_ok(b,
                       rocke_build_qwen3_kv_append_rope_planned_new(&b, &ap, "gfx1250", &plan),
                       "planned append");
    }
    {
        auto odd = ap;
        odd.kv_storage_dtype = "f32";
        const auto plan = default_plan();
        ok &= check_builder_refusal(
            b,
            rocke_build_qwen3_kv_append_rope_planned_new(&b, &odd, "gfx1250", &plan),
            "planned append unknown dtype name",
            "unsupported dtype 'f32'");
        auto odd_dq = dq;
        odd_dq.output_dtype = "f32";
        const rocke_qwen3_kv_cache_dequant_plan_t dplan = {nullptr, true};
        ok &= check_builder_refusal(
            b,
            rocke_build_qwen3_kv_dequant_smoke_planned_new(&b, &odd_dq, "gfx1250", &dplan),
            "planned dequant unknown dtype name",
            "unsupported dtype 'f32'");
    }

    // Output buffers: undersized fails with ROCKE_ERR_VALUE, never truncates.
    char tiny[8];
    std::memset(tiny, 'x', sizeof(tiny));
    ok &= check(rocke_qwen3_kv_cache_dequant_spec_kernel_name(&dq, tiny, sizeof(tiny))
                        == ROCKE_ERR_VALUE
                    && tiny[0] == '\0',
                "dequant kernel_name undersized buffer");
    ok &= check(rocke_qwen3_kv_cache_append_rope_spec_kernel_name(&ap, tiny, 0) == ROCKE_ERR_VALUE,
                "append kernel_name empty buffer");
    char exact[128];
    const size_t n = std::strlen("rocke_gfx1250_qwen3_kv_dequant_d64_fp8e4m3_bf16");
    ok &= check(rocke_qwen3_kv_cache_dequant_spec_kernel_name(&dq, exact, n + 1) == ROCKE_OK,
                "dequant kernel_name exact fit");
    ok &= check(rocke_qwen3_kv_cache_dequant_spec_kernel_name(&dq, exact, n) == ROCKE_ERR_VALUE,
                "dequant kernel_name one byte short");

    // A prefix of any length is kept whole (Python builds any name): the
    // twin's name buffer follows the name.
    const std::string huge(3000, 'n');
    static char big[8192];
    auto a2 = ap;
    a2.name = huge.c_str();
    ok &= check(rocke_qwen3_kv_cache_append_rope_spec_kernel_name(&a2, big, sizeof(big)) == ROCKE_OK
                    && std::strlen(big) == 3000 + std::strlen("_d64_b16_kvh4_bf16_kvbf16_rope"),
                "append kernel_name long prefix");
    ok &= build_ok(b, rocke_build_qwen3_kv_append_rope_new(&b, &a2, "gfx1250"), "long append name");
    auto d2 = dq;
    d2.name = huge.c_str();
    ok &= check(rocke_qwen3_kv_cache_dequant_spec_kernel_name(&d2, big, sizeof(big)) == ROCKE_OK
                    && std::strlen(big) == 3000 + std::strlen("_d64_fp8e4m3_bf16"),
                "dequant kernel_name long prefix");
    ok &= build_ok(
        b, rocke_build_qwen3_kv_dequant_smoke_new(&b, &d2, "gfx1250"), "long dequant name");
    {
        // A planned kernel name of any length is used as it is.
        auto plan = default_plan();
        plan.kernel_name = huge.c_str();
        ok &= build_ok(b,
                       rocke_build_qwen3_kv_append_rope_planned_new(&b, &ap, "gfx1250", &plan),
                       "long planned append name");
        const rocke_qwen3_kv_cache_dequant_plan_t dplan = {huge.c_str(), true};
        ok &= build_ok(b,
                       rocke_build_qwen3_kv_dequant_smoke_planned_new(&b, &dq, "gfx1250", &dplan),
                       "long planned dequant name");
    }
    // A control character stays in the name.
    a2.name = "q\nk";
    ok &= check(rocke_qwen3_kv_cache_append_rope_spec_kernel_name(&a2, big, sizeof(big)) == ROCKE_OK
                    && std::strcmp(big, "q\nk_d64_b16_kvh4_bf16_kvbf16_rope") == 0,
                "kernel_name keeps a control character");

    // The valid builds, every dtype pair of both kernels.
    for(const char* kv : {"fp8e4m3", "bf8e5m2"})
        for(const char* out : {"fp16", "bf16"})
        {
            auto s = rocke_qwen3_kv_cache_dequant_spec_default();
            s.kv_storage_dtype = kv;
            s.output_dtype = out;
            ok &= build_ok(
                b, rocke_build_qwen3_kv_dequant_smoke_new(&b, &s, "gfx1250"), "valid dequant");
        }
    for(const char* in : {"fp16", "bf16"})
        for(const char* kv : {"bf16", "fp8e4m3", "bf8e5m2"})
            for(bool rope : {true, false})
            {
                auto s = rocke_qwen3_kv_cache_append_rope_spec_default();
                s.input_dtype = in;
                s.kv_storage_dtype = kv;
                s.use_rope = rope;
                ok &= build_ok(
                    b, rocke_build_qwen3_kv_append_rope_new(&b, &s, "gfx1250"), "valid append");
            }
    return ok;
}

// Fail the Nth allocation of `call` for N = 1, 2, ... until a call completes
// with the injection unfired. `call` runs the entry under test and must disarm
// (the harness's own allocations are not the subject) as soon as it returns.
// `check_failed` examines the result of a call the injection hit; `check_ok`
// that of one it did not.
template <typename Call, typename CheckFailed, typename CheckOk>
bool sweep_allocation_failures(const char* label,
                               Call call,
                               CheckFailed check_failed,
                               CheckOk check_ok)
{
    for(long nth = 1; nth < 200000; ++nth)
    {
        arm(nth);
        auto result = call();
        disarm();
        if(!g_fired)
        {
            bool ok = check_ok(result);
            if(kMallocHook && nth < 2)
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

// A build sweep: a failed allocation is a refusal (NULL kernel, sticky error),
// and the builder is still freeable; a build the injection did not hit is
// whole.
template <typename Build>
bool sweep_build(const char* label, bool expect_built, Build build)
{
    return sweep_allocation_failures(
        label,
        [&]() {
            std::memset(&g_builder, 0, sizeof(g_builder));
            rocke_kernel_def_t* k = build();
            disarm();
            return k;
        },
        [&](rocke_kernel_def_t* k) {
            const bool reported = k == nullptr && !rocke_ir_builder_ok(&g_builder);
            rocke_ir_builder_free(&g_builder);
            return reported;
        },
        [&](rocke_kernel_def_t* k) {
            const bool whole = expect_built ? (k != nullptr && rocke_ir_builder_ok(&g_builder))
                                            : (k == nullptr && !rocke_ir_builder_ok(&g_builder));
            rocke_ir_builder_free(&g_builder);
            return check(whole, label);
        });
}

bool test_allocation_failures()
{
    bool ok = true;
    const auto dq = dequant_spec();
    const auto ap = rocke_qwen3_kv_cache_append_rope_spec_default();
    const rocke_qwen3_kv_cache_dequant_plan_t dplan = {"planned_dequant", true};
    const auto aplan = default_plan();

    ok &= sweep_build("dequant build", true, [&]() {
        return rocke_build_qwen3_kv_dequant_smoke_new(&g_builder, &dq, "gfx1250");
    });
    ok &= sweep_build("append build", true, [&]() {
        return rocke_build_qwen3_kv_append_rope_new(&g_builder, &ap, "gfx1250");
    });
    ok &= sweep_build("planned dequant build", true, [&]() {
        return rocke_build_qwen3_kv_dequant_smoke_planned_new(&g_builder, &dq, "gfx1250", &dplan);
    });
    ok &= sweep_build("planned append build", true, [&]() {
        return rocke_build_qwen3_kv_append_rope_planned_new(&g_builder, &ap, "gfx1250", &aplan);
    });
    // The same under refusals that format a long message.
    ok &= sweep_build("dequant refusal (unknown arch)", false, [&]() {
        return rocke_build_qwen3_kv_dequant_smoke_new(&g_builder, &dq, "gfx000");
    });
    ok &= sweep_build("append refusal (foreign arch)", false, [&]() {
        return rocke_build_qwen3_kv_append_rope_new(&g_builder, &ap, "gfx950");
    });
    auto bad_ap = ap;
    bad_ap.block_size = 32;
    ok &= sweep_build("append refusal (validator)", false, [&]() {
        return rocke_build_qwen3_kv_append_rope_new(&g_builder, &bad_ap, "gfx1250");
    });
    ok &= sweep_build("planned append refusal (unknown arch)", false, [&]() {
        return rocke_build_qwen3_kv_append_rope_planned_new(&g_builder, &ap, "gfx000", &aplan);
    });

    // kernel_name: OK with the text, or a failure status and a terminated,
    // empty buffer.
    static char name_out[256];
    ok &= sweep_allocation_failures(
        "dequant kernel_name",
        [&]() {
            std::memset(name_out, 'x', sizeof(name_out));
            const rocke_status_t st
                = rocke_qwen3_kv_cache_dequant_spec_kernel_name(&dq, name_out, sizeof(name_out));
            disarm();
            return st;
        },
        [&](rocke_status_t st) { return st != ROCKE_OK && name_out[0] == '\0'; },
        [&](rocke_status_t st) {
            return check(st == ROCKE_OK, "dequant kernel_name without a failed allocation");
        });
    ok &= sweep_allocation_failures(
        "append kernel_name",
        [&]() {
            std::memset(name_out, 'x', sizeof(name_out));
            const rocke_status_t st = rocke_qwen3_kv_cache_append_rope_spec_kernel_name(
                &ap, name_out, sizeof(name_out));
            disarm();
            return st;
        },
        [&](rocke_status_t st) { return st != ROCKE_OK && name_out[0] == '\0'; },
        [&](rocke_status_t st) {
            return check(st == ROCKE_OK, "append kernel_name without a failed allocation");
        });

    // spec_validate on a refusal and arch_supported on an unknown arch: false
    // with a non-empty reason (the text or "out of memory").
    auto bad_dq = dq;
    bad_dq.head_dim = 3;
    static char reason[1024];
    ok &= sweep_allocation_failures(
        "dequant validate refusal",
        [&]() {
            reason[0] = '\0';
            const bool v
                = rocke_qwen3_kv_cache_dequant_spec_validate(&bad_dq, reason, sizeof(reason));
            disarm();
            return v;
        },
        [&](bool v) { return !v && reason[0] != '\0'; },
        [&](bool v) {
            return check(!v && std::strcmp(reason, "Qwen3-30B-A3B head_dim must be 64") == 0,
                         "dequant validate refusal text");
        });
    ok &= sweep_allocation_failures(
        "append validate refusal",
        [&]() {
            reason[0] = '\0';
            const bool v
                = rocke_qwen3_kv_cache_append_rope_spec_validate(&bad_ap, reason, sizeof(reason));
            disarm();
            return v;
        },
        [&](bool v) { return !v && reason[0] != '\0'; },
        [&](bool v) {
            return check(
                !v && std::strcmp(reason, "Qwen3-30B-A3B KV scaffold is fixed at d64 block16") == 0,
                "append validate refusal text");
        });
    ok &= sweep_allocation_failures(
        "arch_supported unknown arch",
        [&]() {
            reason[0] = '\0';
            const bool v = rocke_qwen3_kv_cache_arch_supported("gfx000", reason, sizeof(reason));
            disarm();
            return v;
        },
        [&](bool v) { return !v && reason[0] != '\0'; },
        [&](bool v) {
            return check(!v && contains(reason, "unknown gfx target 'gfx000'"),
                         "arch_supported refusal text");
        });
    return ok;
}

} // namespace

// The strides Python computes exactly (block_size * num_kv_heads * head_dim and
// num_kv_heads * head_dim) must not wrap in the default entry: past a C int the
// build refuses (a NotImplementedError class); at the last count that fits it
// builds with the exact stride. The planned entries run the validating entry's
// checks on the values they are given.
bool test_strides_and_plan_contract()
{
    bool ok = true;
    rocke_ir_builder_t b;
    auto ap = rocke_qwen3_kv_cache_append_rope_spec_default();
    const int fits = (INT_MAX / (ap.block_size * ap.head_dim)); // 1024 * n <= INT_MAX
    ap.num_kv_heads = fits;
    std::memset(&b, 0, sizeof b);
    ok &= build_ok(
        b, rocke_build_qwen3_kv_append_rope_new(&b, &ap, "gfx1250"), "last stride that fits");
    for(const int heads : {fits + 1, 1 << 21, 1 << 30, INT_MAX})
    {
        ap.num_kv_heads = heads;
        std::memset(&b, 0, sizeof b);
        ok &= check_builder_refusal(b,
                                    rocke_build_qwen3_kv_append_rope_new(&b, &ap, "gfx1250"),
                                    "strides past a C int are refused, not wrapped",
                                    "outside a C int");
    }
    // The planned entries take the caller's plan as given (the header says why),
    // and refuse a dtype name the build does not know.
    auto spec = rocke_qwen3_kv_cache_append_rope_spec_default();
    rocke_qwen3_kv_cache_append_rope_plan_t plan{};
    plan.block_size = spec.block_size;
    plan.num_kv_heads = spec.num_kv_heads;
    plan.head_dim = spec.head_dim;
    plan.half_head_dim = spec.head_dim / 2;
    plan.stride_0 = spec.block_size * spec.num_kv_heads * spec.head_dim;
    plan.stride_1 = spec.num_kv_heads * spec.head_dim;
    plan.bf16_branch = true;
    plan.quant_dtype = "bf16";
    plan.not_bf16 = false;
    std::memset(&b, 0, sizeof b);
    ok &= build_ok(b,
                   rocke_build_qwen3_kv_append_rope_planned_new(&b, &spec, "gfx1250", &plan),
                   "plan builds");
    auto bad_dtype = spec;
    bad_dtype.input_dtype = "f32";
    std::memset(&b, 0, sizeof b);
    ok &= check_builder_refusal(
        b,
        rocke_build_qwen3_kv_append_rope_planned_new(&b, &bad_dtype, "gfx1250", &plan),
        "spec dtype name is refused by the build",
        "unsupported dtype 'f32'");
    auto dq = rocke_qwen3_kv_cache_dequant_spec_default();
    dq.kv_storage_dtype = "fp8e4m3";
    rocke_qwen3_kv_cache_dequant_plan_t dplan{};
    dplan.fp8_branch = true;
    std::memset(&b, 0, sizeof b);
    ok &= build_ok(b,
                   rocke_build_qwen3_kv_dequant_smoke_planned_new(&b, &dq, "gfx1250", &dplan),
                   "dequant plan builds");
    dq.output_dtype = "f32";
    std::memset(&b, 0, sizeof b);
    ok &= check_builder_refusal(
        b,
        rocke_build_qwen3_kv_dequant_smoke_planned_new(&b, &dq, "gfx1250", &dplan),
        "dequant plan dtype name is refused by the build",
        "unsupported dtype 'f32'");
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
        ok &= test_strides_and_plan_contract();
        ok &= test_allocation_failures();
    };
    run_all();
    const long live_before = g_live_allocs;
    run_all();
    ok &= no_leak_since(live_before);
    std::fprintf(stderr, ok ? "PASS\n" : "FAIL\n");
    return ok ? 0 : 1;
}
