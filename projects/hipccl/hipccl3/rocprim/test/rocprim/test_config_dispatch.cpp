// MIT License
//
// Copyright (c) 2022-2026 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "../common_test_header.hpp"

#include <rocprim/device/config_types.hpp>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <vector>

#include "../../common/utils_device_ptr.hpp"

using rocprim::detail::target_arch;

__global__
void write_target_arch([[maybe_unused]] target_arch host_arch, int* __restrict__ result)
{
#if !defined(ROCPRIM_TARGET_SPIRV)
    static constexpr auto arch = rocprim::detail::device_target_arch();

    if constexpr(!ROCPRIM_IS_GENERIC())
    {
        *result = arch == host_arch;
    }
    else
    {
        *result = -2;
    }
#else
    *result = -1;
#endif
}

// If this compile then
TEST(RocprimConfigDispatchTests, StrEqualN)
{
    using rocprim::detail::prefix_equals;

    static_assert(prefix_equals("", "", 0), "");
    ASSERT_TRUE(prefix_equals("", "", 0));
    static_assert(prefix_equals("a", "ab", 1), "");
    ASSERT_TRUE(prefix_equals("a", "ab", 1));
    static_assert(prefix_equals("prefix", "prefixaaa", 6), "");
    ASSERT_TRUE(prefix_equals("prefix", "prefixaaa", 6));

    static_assert(!prefix_equals("a", "b", 0), "");
    ASSERT_FALSE(prefix_equals("a", "b", 0));
    static_assert(!prefix_equals("a", "b", 1), "");
    ASSERT_FALSE(prefix_equals("a", "b", 1));
    static_assert(!prefix_equals("a", "", 1), "");
    ASSERT_FALSE(prefix_equals("a", "", 1));
    static_assert(!prefix_equals("", "b", 100), "");
    ASSERT_FALSE(prefix_equals("", "b", 100));
    static_assert(!prefix_equals("prefix", "prefixaaa", 7), "");
    ASSERT_FALSE(prefix_equals("prefix", "prefixaaa", 7));
    static_assert(!prefix_equals("hasprefix", "hasp", 4), "");
    ASSERT_FALSE(prefix_equals("hasprefix", "hasp", 4));

    // '-' and '_' equivalence tests
    static_assert(prefix_equals("a_b", "a-b", 3), "");
    ASSERT_TRUE(prefix_equals("a_b", "a-b", 3));
    static_assert(!prefix_equals("a-b", "a_b", 3), "");
    ASSERT_FALSE(prefix_equals("a-b", "a_b", 3));
    static_assert(!prefix_equals("a_b", "a--b", 4), "");
    ASSERT_FALSE(prefix_equals("a_b", "a--b", 4));
}

TEST(RocprimConfigDispatchTests, GetTargetArch)
{
    using rocprim::detail::get_target_arch_from_name;

    static_assert(get_target_arch_from_name("gfx_nonexisting", 7) == target_arch::unknown);
    ASSERT_TRUE(get_target_arch_from_name("gfx_nonexisting", 7) == target_arch::unknown);
    static_assert(get_target_arch_from_name("gfx803", 6) == target_arch::gfx803);
    ASSERT_TRUE(get_target_arch_from_name("gfx803", 6) == target_arch::gfx803);
    static_assert(get_target_arch_from_name("gfx1250-strict", 14) == target_arch::gfx1250);
    ASSERT_TRUE(get_target_arch_from_name("gfx1250-strict", 14) == target_arch::gfx1250);
    static_assert(get_target_arch_from_name("gfx1251", 7) == target_arch::gfx1251);
    ASSERT_TRUE(get_target_arch_from_name("gfx1251", 7) == target_arch::gfx1251);
    static_assert(get_target_arch_from_name("gfx90c", 6) == target_arch::gfx90c);
    ASSERT_TRUE(get_target_arch_from_name("gfx90c", 6) == target_arch::gfx90c);
    static_assert(rocprim::detail::gen_from_target_arch(target_arch::gfx90c)
                  == rocprim::detail::gen::gcn5);

    // Unrecognized concrete archs and generic targets are unknown
    static_assert(get_target_arch_from_name("gfx902", 6) == target_arch::unknown);
    ASSERT_TRUE(get_target_arch_from_name("gfx902", 6) == target_arch::unknown);
    static_assert(get_target_arch_from_name("gfx10_3_generic", 15) == target_arch::unknown);
    ASSERT_TRUE(get_target_arch_from_name("gfx10_3_generic", 15) == target_arch::unknown);
}

TEST(RocprimConfigDispatchTests, GenericTargetName)
{
    using rocprim::detail::is_generic_target_name;

    // __amdgcn_processor__ spells generic targets with '_'
    static_assert(is_generic_target_name("gfx9_generic"));
    static_assert(is_generic_target_name("gfx9_4_generic"));
    static_assert(is_generic_target_name("gfx10_1_generic"));
    static_assert(is_generic_target_name("gfx10_3_generic"));
    static_assert(is_generic_target_name("gfx11_generic"));
    static_assert(is_generic_target_name("gfx12_generic"));
    static_assert(is_generic_target_name("gfx12_5_generic"));
    // Target id spelling
    static_assert(is_generic_target_name("gfx10-3-generic"));
    ASSERT_TRUE(is_generic_target_name("gfx10-3-generic"));

    static_assert(!is_generic_target_name(""));
    static_assert(!is_generic_target_name("generic"));
    static_assert(!is_generic_target_name("_generic_"));
    static_assert(!is_generic_target_name("gfx902"));
    static_assert(!is_generic_target_name("gfx1030"));
    static_assert(!is_generic_target_name("gfx1250_strict"));
    static_assert(!is_generic_target_name("gfx10_3_generic_x"));
    static_assert(!is_generic_target_name("gfx10_3generic"));
    ASSERT_FALSE(is_generic_target_name("gfx902"));

#if !defined(__HIP_DEVICE_COMPILE__)
    // The host pass never knows the runtime arch
    static_assert(!rocprim::detail::device_target_is_concrete());
#endif
}

TEST(RocprimConfigDispatchTests, HostMatchesDevice)
{
    const int device_id = test_common_utils::obtain_device_from_ctest();
    SCOPED_TRACE(testing::Message() << "with device_id = " << device_id);
    HIP_CHECK(hipSetDevice(device_id));

    // Test with both the default stream (0) and in hipStreamLegacy,
    // since they take different code paths through rocprim::detail::get_device_from_stream.
    for(const hipStream_t stream : {static_cast<hipStream_t>(hipStreamDefault), hipStreamLegacy})
    {
        target_arch host_arch;
        HIP_CHECK(rocprim::detail::host_target_arch(stream, host_arch));

        int* result_ptr = nullptr;
        HIP_CHECK(common::hipMallocHelper(&result_ptr, sizeof(result_ptr)));

        hipLaunchKernelGGL(write_target_arch, dim3(1), dim3(1), 0, stream, host_arch, result_ptr);
        HIP_CHECK(hipGetLastError());

        int result = -1;
        HIP_CHECK(hipMemcpy(&result, result_ptr, sizeof(result), hipMemcpyDeviceToHost));

        if(result != -1)
        {
            if(result != -2)
            {
                ASSERT_NE(host_arch, target_arch::invalid);
                ASSERT_EQ(result, 1);
            }
            else
            {
                GTEST_SKIP() << "Generic build: result is null; skipping arch match assertion.";
            }
        }
        else
        {
            GTEST_SKIP() << "SPIR-V build: result is null; skipping arch match assertion.";
        }

        HIP_CHECK(hipFree(result_ptr));
    }
}

TEST(RocprimConfigDispatchTests, ParseCommonArches)
{
    using rocprim::detail::parse_gcn_arch;
    using rocprim::detail::target_arch;

    ASSERT_EQ(parse_gcn_arch(""), target_arch::unknown);
    ASSERT_EQ(parse_gcn_arch("not a gfx arch"), target_arch::unknown);
    ASSERT_EQ(parse_gcn_arch(":"), target_arch::unknown);
    ASSERT_EQ(parse_gcn_arch("g:"), target_arch::unknown);

    ASSERT_EQ(parse_gcn_arch("gfx803"), target_arch::gfx803);
    ASSERT_EQ(parse_gcn_arch("gfx900:sramecc+"), target_arch::gfx900);
    ASSERT_EQ(parse_gcn_arch("gfx906:::"), target_arch::gfx906);
    ASSERT_EQ(parse_gcn_arch("gfx908:"), target_arch::gfx908);
    ASSERT_EQ(parse_gcn_arch("gfx90a:sramecc+:xnack-"), target_arch::gfx90a);
    ASSERT_EQ(parse_gcn_arch("gfx90c:xnack-"), target_arch::gfx90c);
    ASSERT_EQ(parse_gcn_arch("gfx902"), target_arch::unknown);

    // gfx1250-strict is mapped to gfx1250
    ASSERT_EQ(parse_gcn_arch("gfx1250"), target_arch::gfx1250);
    ASSERT_EQ(parse_gcn_arch("gfx1250-strict"), target_arch::gfx1250);
    ASSERT_EQ(parse_gcn_arch("gfx1250-strict:sramecc+:xnack-"), target_arch::gfx1250);
    ASSERT_EQ(parse_gcn_arch("gfx1251"), target_arch::gfx1251);
}

#ifndef _WIN32
TEST(RocprimConfigDispatchTests, DeviceIdFromStream)
{
    using rocprim::detail::get_device_from_stream;

    const int device_id = test_common_utils::obtain_device_from_ctest();
    SCOPED_TRACE(testing::Message() << "with device_id = " << device_id);
    HIP_CHECK(hipSetDevice(device_id));

    int                          result;
    static constexpr hipStream_t default_stream = 0;
    HIP_CHECK(get_device_from_stream(default_stream, result));
    ASSERT_EQ(result, device_id);

    HIP_CHECK(get_device_from_stream(hipStreamPerThread, result));
    ASSERT_EQ(result, device_id);

    // hipStreamLegacy support was added in ROCm 6.2.0
    #if(HIP_VERSION_MAJOR > 6 || (HIP_VERSION_MAJOR == 6 && HIP_VERSION_MINOR >= 2))
    HIP_CHECK(get_device_from_stream(hipStreamLegacy, result));
    ASSERT_EQ(result, device_id);
    #endif

    hipStream_t stream;
    HIP_CHECK(hipStreamCreate(&stream));
    HIP_CHECK(get_device_from_stream(stream, result));
    HIP_CHECK(hipStreamDestroy(stream));
    ASSERT_EQ(result, device_id);

    HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    HIP_CHECK(get_device_from_stream(stream, result));
    HIP_CHECK(hipStreamDestroy(stream));
    ASSERT_EQ(result, device_id);

    HIP_CHECK(hipStreamCreate(&stream));
    HIP_CHECK(hipStreamDestroy(stream));
    ASSERT_EQ(get_device_from_stream(stream, result), hipErrorInvalidHandle);
}
#endif

namespace
{
struct dummy_wavefront_config
{};

struct dummy_wavefront_selector
{
    using targets    = rocprim::detail::comp_targets<
        rocprim::detail::comp_target<rocprim::detail::gen::cdna4>,
        rocprim::detail::comp_target<rocprim::detail::gen::cdna5>,
        rocprim::detail::comp_target<rocprim::detail::gen::unknown>>;
    using param_type = dummy_wavefront_config;
};

__global__
void check_target_wavefront_size_pass_independent()
{
    using rocprim::detail::comp_target;
    using rocprim::detail::gen;
    using rocprim::detail::target_config;

    static_assert(target_config<dummy_wavefront_config,
                                dummy_wavefront_selector,
                                comp_target<gen::cdna4>>::wavefront
                  == rocprim::arch::wavefront::target::size64);
    static_assert(target_config<dummy_wavefront_config,
                                dummy_wavefront_selector,
                                comp_target<gen::cdna5>>::wavefront
                  == rocprim::arch::wavefront::target::size32);
    static_assert(target_config<dummy_wavefront_config,
                                dummy_wavefront_selector,
                                comp_target<gen::unknown>>::wavefront
                  == rocprim::arch::wavefront::target::dynamic);

    constexpr int visited = []()
    {
        int n = 0;
        dummy_wavefront_selector::targets::for_each([&](auto) { ++n; });
        return n;
    }();
#if defined(__LLVM_INSTR_PROFILE_GENERATE)
    static_assert(visited == 3);
#else
    static_assert(
        visited == (rocprim::detail::device_target_is_concrete() ? 1 : 3));
#endif
}
} // namespace

namespace rocprim
{
namespace detail
{

using Targets
    = comp_targets<comp_target<gen::rdna2, target_arch::gfx1030, gpu::rx6900, rep::amdgcn>,
                   comp_target<gen::rdna3, target_arch::gfx1100, gpu::rx7900, rep::amdgcn>,
                   comp_target<gen::cdna1, target_arch::gfx908, gpu::mi100, rep::amdgcn>,
                   comp_target<gen::cdna2, target_arch::gfx90a, gpu::mi210, rep::amdgcn>,
                   comp_target<gen::cdna3, target_arch::gfx942, gpu::mi300x, rep::amdgcn>,
                   comp_target<gen::cdna3, target_arch::gfx942, gpu::mi300a, rep::amdgcn>,
                   comp_target<gen::rdna4, target_arch::gfx1200, gpu::rx9060, rep::amdgcn>,
                   comp_target<gen::rdna4, target_arch::gfx1201, gpu::rx9070, rep::amdgcn>,
                   comp_target<gen::cdna4, target_arch::gfx950, gpu::mi350x, rep::amdgcn>,
                   comp_target<gen::unknown, target_arch::unknown, gpu::generic, rep::amdgcn>>;

struct test_config_params
{
    kernel_config_params kernel_config{};

    __host__ __device__
    inline bool          operator==(test_config_params other) const
    {
        return (kernel_config.block_size == other.kernel_config.block_size)
               && (kernel_config.items_per_thread == other.kernel_config.items_per_thread);
    }
};

template<unsigned int BlockSize, unsigned int ItemsPerThread, class TargetsInput>
struct TestSelector
{
    using targets    = TargetsInput;
    using param_type = test_config_params;

    param_type params;

    template<class Target>
    constexpr TestSelector(Target)
        : params(test_config_params{
              {BlockSize, ItemsPerThread}
    })
    {}
};

template<class TargetsInput>
struct TestSelector2
{
    using targets    = TargetsInput;
    using param_type = test_config_params;

    param_type params;

    template<class Target>
    constexpr param_type picker_helper()
    {
        constexpr auto arch = Target::i;
        constexpr auto gen  = Target::g;
        constexpr auto gpu  = Target::s;

        // Assign unique configs per architecture/gen/GPU
        if constexpr(arch == target_arch::gfx1030 && gen == gen::rdna2 && gpu == gpu::rx6900)
        {
            return param_type{
                {64, 1}
            };
        }
        else if constexpr(arch == target_arch::gfx1100 && gen == gen::rdna3 && gpu == gpu::rx7900)
        {
            return param_type{
                {128, 2}
            };
        }
        else if constexpr(arch == target_arch::gfx908 && gen == gen::cdna1 && gpu == gpu::mi100)
        {
            return param_type{
                {192, 3}
            };
        }
        else if constexpr(arch == target_arch::gfx90a && gen == gen::cdna2 && gpu == gpu::mi210)
        {
            return param_type{
                {256, 4}
            };
        }
        else if constexpr(arch == target_arch::gfx942 && gen == gen::cdna3 && gpu == gpu::mi300x)
        {
            return param_type{
                {320, 5}
            };
        }
        else if constexpr(arch == target_arch::gfx942 && gen == gen::cdna3 && gpu == gpu::mi300a)
        {
            return param_type{
                {384, 6}
            };
        }
        else if constexpr(arch == target_arch::gfx1200 && gen == gen::rdna4 && gpu == gpu::rx9060)
        {
            return param_type{
                {448, 7}
            };
        }
        else if constexpr(arch == target_arch::gfx1201 && gen == gen::rdna4 && gpu == gpu::rx9070)
        {
            return param_type{
                {512, 8}
            };
        }
        else if constexpr(arch == target_arch::gfx950 && gen == gen::cdna4 && gpu == gpu::mi350x)
        {
            return param_type{
                {576, 9}
            };
        }
        else
        {
            // Default fallback for unknown targets
            return param_type{
                {1, 1}
            };
        }
    }

    template<class Target>
    constexpr TestSelector2(Target) : params(picker_helper<Target>())
    {}
};

} // namespace detail
} // namespace rocprim

// This test needs to be changed once the selection logic changes for most_common_config.
TEST(RocprimConfigDispatchTests, MostCommonConfig)
{
    using namespace rocprim::detail;

    // 1. Default-constructed target (all unknowns) should return itself.
    ASSERT_EQ(most_common_config<Targets>(target()), target());
    // 2. Exact match (same arch & gpu) should return that target.
    ASSERT_EQ(most_common_config<Targets>(target(target_arch::gfx1200, gpu::rx9060)),
              target(target_arch::gfx1200, gpu::rx9060));
    // 3. Unknown arch/gpu combination should return default unknown.
    ASSERT_EQ(most_common_config<Targets>(target(target_arch::gfx906, gpu::mi50)), target());
    // 4. Multiple entries with same arch — latest wins (mi300a over mi300x).
    ASSERT_EQ(most_common_config<Targets>(target(target_arch::gfx942, gpu::mi308x)),
              target(target_arch::gfx942, gpu::mi300a));
    // 5. Target with same generation but unknown arch — picks matching gen target.
    ASSERT_EQ(most_common_config<Targets>(target(target_arch::gfx1102)),
              target(target_arch::gfx1100, gpu::rx7900));
    // 6. Generation-only match (no arch/gpu known).
    ASSERT_EQ(most_common_config<Targets>(target(gen::rdna2)),
              target(target_arch::gfx1030, gpu::rx6900));
    // 7. Arch-only match (gpu::generic, known arch).
    ASSERT_EQ(most_common_config<Targets>(target(target_arch::gfx90a)),
              target(target_arch::gfx90a, gpu::mi210));
    // 8. If gen has multiple matching targets (cdna3), latest listed is chosen.
    ASSERT_EQ(most_common_config<Targets>(target(gen::cdna3)),
              target(target_arch::gfx942, gpu::mi300a));
}

// This test needs to be changed once the selection logic changes for most_common_config.
TEST(RocprimConfigDispatchTests, DefaultSelectConfig)
{
    using namespace rocprim::detail;

    using Selector = TestSelector2<Targets>;
    using Params   = typename Selector::param_type;

    auto cfg = [](target t) { return default_select_config<Selector>(t); };

    // 1. Default target (unknown)
    ASSERT_EQ(cfg(target()),
              (Params{
                  {1, 1}
    }));

    // 2. Exact match (gfx1200, rx9060)
    ASSERT_EQ(cfg(target(target_arch::gfx1200, gpu::rx9060)),
              (Params{
                  {448, 7}
    }));

    // 3. Unknown arch/gpu
    ASSERT_EQ(cfg(target(target_arch::gfx906, gpu::mi50)),
              (Params{
                  {1, 1}
    }));

    // 4. Multiple entries same arch (gfx942) — latest wins (mi300a)
    ASSERT_EQ(cfg(target(target_arch::gfx942, gpu::mi308x)),
              (Params{
                  {384, 6}
    }));

    // 5. Same gen but unknown arch (gfx1102)
    ASSERT_EQ(cfg(target(target_arch::gfx1102)),
              (Params{
                  {128, 2}
    }));

    // 6. Generation-only match (rdna2)
    ASSERT_EQ(cfg(target(gen::rdna2)),
              (Params{
                  {64, 1}
    }));

    // 7. Arch-only match (gfx90a)
    ASSERT_EQ(cfg(target(target_arch::gfx90a)),
              (Params{
                  {256, 4}
    }));

    // 8. Generation with multiple matches (cdna3 -> gfx942/mi300a)
    ASSERT_EQ(cfg(target(gen::cdna3)),
              (Params{
                  {384, 6}
    }));

    // 9. Other targets in the list
    ASSERT_EQ(cfg(target(target_arch::gfx1201, gpu::rx9070)),
              (Params{
                  {512, 8}
    }));
    ASSERT_EQ(cfg(target(target_arch::gfx950, gpu::mi350x)),
              (Params{
                  {576, 9}
    }));
}

TEST(RocprimConfigDispatchTests, ExecuteLaunchPlan)
{
    using namespace rocprim::detail;
    using EmptyTargets
        = comp_targets<comp_target<gen::unknown, target_arch::unknown, gpu::generic, rep::amdgcn>>;
    using Config = rocprim::default_config;

    constexpr unsigned int block_size = 256;
    constexpr unsigned int ipt        = 2;

    hipStream_t stream = 0;

    const target current_target(stream);

    target* d_output;
    HIP_CHECK(hipMalloc(&d_output, sizeof(target)));

    auto kernel = [=](auto arch_config) { *d_output = decltype(arch_config)::config_target; };

    HIP_CHECK((execute_launch_plan<Config,
                                   TestSelector<block_size, ipt, EmptyTargets>,
                                   default_config_static_selector>(current_target,
                                                                   kernel,
                                                                   dim3(1),
                                                                   dim3(block_size),
                                                                   0,
                                                                   stream)));

    // Impossible target
    target h_output{gen::cdna4, target_arch::gfx942, gpu::rx6900, rep::spirv};
    HIP_CHECK(hipMemcpy(&h_output, d_output, sizeof(target), hipMemcpyDeviceToHost));
    // Compared to targets with only unknown inside.
    ASSERT_EQ(target(), h_output);

    HIP_CHECK((execute_launch_plan<Config,
                                   TestSelector<block_size, ipt, Targets>,
                                   default_config_static_selector>(current_target,
                                                                   kernel,
                                                                   dim3(1),
                                                                   dim3(block_size),
                                                                   0,
                                                                   stream)));

    // Impossible target
    h_output = target{gen::cdna4, target_arch::gfx942, gpu::rx6900, rep::spirv};
    HIP_CHECK(hipMemcpy(&h_output, d_output, sizeof(target), hipMemcpyDeviceToHost));
    // Should have the same targets as most_common_config.
    ASSERT_EQ(most_common_config<Targets>(current_target), h_output);

    // Clean up
    HIP_CHECK(hipFree(d_output));
}

TEST(RocprimConfigDispatchTests, SelectedTargets)
{
    using namespace rocprim::detail;

    constexpr target t_gfx1030{gen::rdna2, target_arch::gfx1030, gpu::rx6900};
    constexpr target t_gfx1100{gen::rdna3, target_arch::gfx1100, gpu::rx7900};
    constexpr target t_mi300x{gen::cdna3, target_arch::gfx942, gpu::mi300x};
    constexpr target t_mi300a{gen::cdna3, target_arch::gfx942, gpu::mi300a};
    constexpr target t_gfx950{gen::cdna4, target_arch::gfx950, gpu::mi350x};
    constexpr target t_fallback{};

    // 1. Host, spirv and generic targets (unknown arch, not concrete): build everything,
    //    since the runtime arch may be any tuned arch.
    static_assert(Targets::is_selected(t_gfx1030, target_arch::unknown, false));
    static_assert(Targets::is_selected(t_gfx950, target_arch::unknown, false));
    static_assert(Targets::is_selected(t_fallback, target_arch::unknown, false));

    // 2. Unrecognized concrete arch (e.g. gfx902): only the fallback.
    static_assert(Targets::is_selected(t_fallback, target_arch::unknown, true));
    static_assert(!Targets::is_selected(t_gfx950, target_arch::unknown, true));
    static_assert(!Targets::is_selected(t_gfx1030, target_arch::unknown, true));

    // 3. Arch match: every entry of that arch, nothing else.
    static_assert(Targets::is_selected(t_mi300x, target_arch::gfx942, true));
    static_assert(Targets::is_selected(t_mi300a, target_arch::gfx942, true));
    static_assert(!Targets::is_selected(t_gfx950, target_arch::gfx942, true));
    static_assert(!Targets::is_selected(t_fallback, target_arch::gfx942, true));

    // 4. Gen match only (gfx1102 -> rdna3).
    static_assert(Targets::is_selected(t_gfx1100, target_arch::gfx1102, true));
    static_assert(!Targets::is_selected(t_gfx1030, target_arch::gfx1102, true));
    static_assert(!Targets::is_selected(t_fallback, target_arch::gfx1102, true));

    // 5. Recognized arch with no matching entry (gcn5 is not in Targets): only the fallback.
    static_assert(Targets::is_selected(t_fallback, target_arch::gfx906, true));
    static_assert(Targets::is_selected(t_fallback, target_arch::gfx90c, true));
    static_assert(!Targets::is_selected(t_gfx950, target_arch::gfx90c, true));
    static_assert(!Targets::is_selected(t_gfx1030, target_arch::gfx90c, true));
}

// The config the host picks at runtime must have been built by the device pass, both for a
// concrete pass of the same arch and for a generic (or spirv) pass that may run on it.
TEST(RocprimConfigDispatchTests, HostSelectionIsBuiltOnDevice)
{
    using namespace rocprim::detail;

    const target hosts[] = {
        target(target_arch::gfx803),
        target(target_arch::gfx900),
        target(target_arch::gfx906, gpu::mi50),
        target(target_arch::gfx90c),
        target(target_arch::gfx908, gpu::mi100),
        target(target_arch::gfx90a, gpu::mi210),
        target(target_arch::gfx942, gpu::mi300x),
        target(target_arch::gfx942, gpu::mi308x),
        target(target_arch::gfx950, gpu::mi350x),
        target(target_arch::gfx950, gpu::mi355x),
        target(target_arch::gfx1030, gpu::rx6900),
        target(target_arch::gfx1031),
        target(target_arch::gfx1100, gpu::rx7900),
        target(target_arch::gfx1102),
        target(target_arch::gfx1200, gpu::rx9060),
        target(target_arch::gfx1201, gpu::rx9070),
        target(target_arch::gfx1250),
        target(target_arch::gfx1251),
        // Unrecognized concrete arch, e.g. gfx902
        target(),
    };

    for(const target host : hosts)
    {
        SCOPED_TRACE(testing::Message() << "with arch = " << static_cast<unsigned int>(host.i));
        const target chosen = most_common_config<Targets>(host);

        ASSERT_TRUE(Targets::is_selected(chosen, host.i, true));
        ASSERT_TRUE(Targets::is_selected(chosen, target_arch::unknown, false));
    }
}

struct device_selection
{
    rocprim::detail::target      targets[16];
    unsigned int                 count;
    rocprim::detail::target_arch arch;
    bool                         concrete;
    bool                         visits_all;
    int                          is_generic;
};

__global__
void write_device_selection(device_selection* out)
{
    using namespace rocprim::detail;

    unsigned int count = 0;
    Targets::for_each(
        [&](auto t)
        {
            if(count < 16)
                out->targets[count++] = target{t};
        });
    out->count    = count;
    out->arch     = device_target_arch();
    out->concrete = device_target_is_concrete();
#if defined(__LLVM_INSTR_PROFILE_GENERATE)
    // for_each visits every target when the device pass is profile-instrumented.
    out->visits_all = true;
#else
    out->visits_all = false;
#endif
#if !defined(ROCPRIM_TARGET_SPIRV)
    out->is_generic = ROCPRIM_IS_GENERIC();
#else
    out->is_generic = -1;
#endif
}

TEST(RocprimConfigDispatchTests, DeviceSelectionMatchesHost)
{
    using namespace rocprim::detail;

    const int device_id = test_common_utils::obtain_device_from_ctest();
    SCOPED_TRACE(testing::Message() << "with device_id = " << device_id);
    HIP_CHECK(hipSetDevice(device_id));

    const hipStream_t stream = 0;

    device_selection* d_out = nullptr;
    HIP_CHECK(common::hipMallocHelper(&d_out, sizeof(device_selection)));
    hipLaunchKernelGGL(write_device_selection, dim3(1), dim3(1), 0, stream, d_out);
    HIP_CHECK(hipGetLastError());

    device_selection h_out{};
    HIP_CHECK(hipMemcpy(&h_out, d_out, sizeof(h_out), hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(d_out));

    // The generic suffix check agrees with the list of generic targets in config.hpp.
    if(h_out.is_generic != -1)
    {
        ASSERT_EQ(h_out.concrete, h_out.is_generic == 0);
    }

    // The device pass built exactly the targets that is_selected selects.
    // The host pass is never concrete, so for_each visits all the targets here.
    std::vector<target> expected;
    Targets::for_each(
        [&](auto t)
        {
            if(h_out.visits_all || Targets::is_selected(target{t}, h_out.arch, h_out.concrete))
            {
                expected.push_back(target{t});
            }
        });
    ASSERT_EQ(h_out.count, expected.size());
    for(unsigned int i = 0; i < h_out.count; ++i)
    {
        ASSERT_EQ(h_out.targets[i], expected[i]);
    }

    // The config the host launches was built for this device.
    const target chosen = most_common_config<Targets>(target(stream));
    ASSERT_NE(std::find(h_out.targets, h_out.targets + h_out.count, chosen),
              h_out.targets + h_out.count);
}
