/*******************************************************************************
 *
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 *******************************************************************************/
#include "hipblaslt_bench_options.hpp"
#include <Tensile/DataPrefetch.hpp>
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace hipblaslt_bench_options
{
    int32_t& cotenant_cus()
    {
        static int32_t v = 0;
        return v;
    }

    int32_t& cotenant_max_occupancy()
    {
        static int32_t v = 1;
        return v;
    }

    int32_t& sm_count_target()
    {
        static int32_t v = 0;
        return v;
    }

    int32_t& streamk_tile_scheduling_mode()
    {
        static int32_t v = -1;
        return v;
    }

    std::string& streamk_tile_scheduling_mode_str()
    {
        static std::string v;
        return v;
    }

    std::string& hybrid_assignment_policy_str()
    {
        static std::string v;
        return v;
    }

    int32_t resolve_hybrid_assignment_policy(std::string const& canonical, std::string legacy)
    {
        int32_t policy = -1;
        if(canonical == "Default")
            policy = 0;
        else if(canonical == "DynamicWorkQueue")
            policy = 1;
        else if(canonical == "Auto")
            policy = 2;
        else if(!canonical.empty())
            throw std::invalid_argument("hybrid_assignment_policy must be Default, DynamicWorkQueue, or Auto");

        std::transform(legacy.begin(), legacy.end(), legacy.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        int32_t old = -1;
        if(legacy == "off" || legacy == "0")
            old = 0;
        else if(legacy == "on" || legacy == "1")
            old = 1;
        else if(legacy == "auto" || legacy == "2")
            old = 2;
        else if(!legacy.empty())
            throw std::invalid_argument("streamk_tile_scheduling must be off|0, on|1, or auto|2");
        if(policy >= 0 && old >= 0 && policy != old)
            throw std::invalid_argument("Conflicting hybrid_assignment_policy and streamk_tile_scheduling");
        return policy >= 0 ? policy : old;
    }

    int32_t& uniform_summation_order()
    {
        static int32_t v = -1;
        return v;
    }

    std::string& uniform_summation_order_str()
    {
        static std::string v;
        return v;
    }

    int32_t& fast_accum()
    {
        static int32_t v = -1;
        return v;
    }

    std::string& fast_accum_str()
    {
        static std::string v;
        return v;
    }

    bool& verify_strict()
    {
        static bool v = false;
        return v;
    }

    int64_t& verification_failures()
    {
        static int64_t v = 0;
        return v;
    }

    int64_t& extra_check_failures()
    {
        static int64_t v = 0;
        return v;
    }

    int64_t reported_failures()
    {
        return verification_failures() + extra_check_failures();
    }

    int verification_exit_code(int ret)
    {
        if(ret != 0 || !verify_strict() || verification_failures() == 0)
            return ret;
        return 2;
    }

    int32_t& post_bench_verify_iters()
    {
        static int32_t v = 0;
        return v;
    }

    int32_t& icache_rotate()
    {
        static int32_t v = 0;
        return v;
    }

    void apply_icache_rotate()
    {
        int32_t const copies = icache_rotate();
        if(copies < 0 || copies > icache_rotate_max)
            throw std::invalid_argument("--icache_rotate must be from 0 to "
                                        + std::to_string(icache_rotate_max));
        if(copies == 0)
        {
            // The variable may be set without the option; the library then rotates
            // all the same, so report its value. The library ignores an invalid one.
            const char* env = std::getenv("HIPBLASLT_ICACHE_ROTATE_COPIES");
            if(env == nullptr || *env == '\0')
                return;
            char* end        = nullptr;
            errno            = 0;
            long const value = std::strtol(env, &end, 10);
            if(errno == 0 && end != env && *end == '\0' && value > 0 && value <= icache_rotate_max)
                icache_rotate() = static_cast<int32_t>(value);
            return;
        }

        std::string const value = std::to_string(copies);
#ifdef _WIN32
        int const failed = _putenv_s("HIPBLASLT_ICACHE_ROTATE_COPIES", value.c_str());
#else
        int const failed = setenv("HIPBLASLT_ICACHE_ROTATE_COPIES", value.c_str(), 1);
#endif
        if(failed != 0)
            throw std::runtime_error("--icache_rotate: cannot set HIPBLASLT_ICACHE_ROTATE_COPIES");
    }

    std::string& launch_prefetch_AB()
    {
        static std::string v;
        return v;
    }

    void apply_launch_prefetch_AB()
    {
        std::string const& value = launch_prefetch_AB();
        if(value.empty())
        {
            // As for icache_rotate: report what the library does with the variable alone.
            const char* env = std::getenv("HIPBLASLT_LAUNCH_PREFETCH_AB");
            if(env != nullptr && TensileLite::DataPrefetch::parseMode(env))
                launch_prefetch_AB() = env;
            return;
        }

        if(!TensileLite::DataPrefetch::parseMode(value))
            throw std::invalid_argument("--launch_prefetch_AB must be 0, 1 or 2");
#ifdef _WIN32
        int const failed = _putenv_s("HIPBLASLT_LAUNCH_PREFETCH_AB", value.c_str());
#else
        int const failed = setenv("HIPBLASLT_LAUNCH_PREFETCH_AB", value.c_str(), 1);
#endif
        if(failed != 0)
            throw std::runtime_error(
                "--launch_prefetch_AB: cannot set HIPBLASLT_LAUNCH_PREFETCH_AB");
    }
}
