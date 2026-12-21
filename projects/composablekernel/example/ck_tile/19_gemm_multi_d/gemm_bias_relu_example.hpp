// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "gemm_bias_relu.hpp"
#include "ck_tile/host/arg_parser.hpp"
#include "ck_tile/host/device_memory.hpp"
#include "ck_tile/host/fill.hpp"
#include "ck_tile/host/reference/reference_gemm.hpp"

#include <chrono>
#include <string_view>

namespace gemm_bias_relu {

template <typename Arch>
int run_example(int argc, char* argv[])
{
    using Policy        = BiasReluPolicy<Arch>;
    using Raw           = BiasReluKernel<Arch>;
    char prepack_flag[] = "-prepack_w=1";
    for(int i = 1; i < argc; ++i)
        if(std::string_view{argv[i]} == "--prepack-w")
            argv[i] = prepack_flag;

    ArgParser parser;
    parser.insert("m", "1152", "rows of X")
        .insert("n", "12288", "rows of W (multiple of 8)")
        .insert("k", "256", "reduction length (multiple of 8)")
        .insert("prepack_w", "0", "pack W once on the host (gfx950 only, 1 or --prepack-w)")
        .insert("v", "1", "verify all output bits against a host reference")
        .insert("warmup", "5", "warmup iterations")
        .insert("repeat", "50", "timed iterations");
    if(!parser.parse(argc, argv))
        return 1;

    const auto m      = parser.get_int("m");
    const auto n      = parser.get_int("n");
    const auto k      = parser.get_int("k");
    const auto warmup = parser.get_int("warmup");
    const auto repeat = parser.get_int("repeat");
    const auto pack   = parser.get_str("prepack_w");
    if(m <= 0 || n <= 0 || k <= 0 || n % 8 || k % 8 || warmup < 0 || repeat <= 0 ||
       (pack != "0" && pack != "1"))
    {
        parser.print();
        return 1;
    }
    if(!Policy::IsSupportedDevice())
    {
        std::cerr << "This executable does not support the current device: " << get_device_name()
                  << '\n';
        return 1;
    }

    // Validate the selected layout before allocating any host or device tensors. Only a policy
    // with SupportsPrepack instantiates the packed kernel.
    const bool prepack = pack == "1";
    bool supported     = false;
    if(!prepack)
        supported = is_supported<Raw>(make_args<Raw>(m, n, k));
    else if constexpr(Policy::SupportsPrepack)
        supported = is_supported<PackedKernel>(make_args<PackedKernel>(m, n, k));
    if(!supported)
    {
        std::cerr << (prepack ? "--prepack-w requires gfx950, full M/N/K tiles (64/128/64) and "
                                "buffers below 2 GiB\n"
                              : "Unsupported raw W shape: each buffer must be below 2 GiB\n");
        return 1;
    }

    // Small integers and dyadic biases keep FP32 sums exact, independent of reduction order.
    HostTensor<bf16_t> x({m, k}), w({k, n}, {1, k}), bias({n}), y({m, n});
    FillUniformDistributionIntegerValue<bf16_t>{-5, 5, 123}(x);
    FillUniformDistributionIntegerValue<bf16_t>{-5, 5, 456}(w);
    for(int j = 0; j < n; ++j)
        bias(j) = float_to_bf16((j % 31 - 15) * 0.25f);

    DeviceMem dx(x), dw(w.get_element_space_size_in_bytes()), db(bias),
        dy(y.get_element_space_size_in_bytes());
    // Upload W in the selected layout and pick the matching kernel.
    const auto launch = [&] {
        if constexpr(Policy::SupportsPrepack)
        {
            if(prepack)
            {
                const auto start  = std::chrono::steady_clock::now();
                const auto packed = shuffle_b_v0<WeightLayout>(w);
                const std::chrono::duration<double, std::milli> elapsed =
                    std::chrono::steady_clock::now() - start;
                std::cout << "One-time host W prepack: " << elapsed.count()
                          << " ms (excluded from GEMM)\n";
                dw.ToDevice(packed.data());
                return run<PackedKernel>;
            }
        }
        dw.ToDevice(w.data());
        return run<Raw>;
    }();
    const auto ms = launch(dx.GetDeviceBuffer(),
                           dw.GetDeviceBuffer(),
                           db.GetDeviceBuffer(),
                           dy.GetDeviceBuffer(),
                           m,
                           n,
                           k,
                           {nullptr, true, 0, warmup, repeat});
    std::cout << "M=" << m << " N=" << n << " K=" << k << " " << ms << " ms, "
              << 2.0 * m * n * k / (ms * 1e9) << " TFLOP/s\n";
    if(!parser.get_int("v"))
        return 0;

    dy.FromDevice(y.data());
    HostTensor<float> acc({m, n});
    reference_gemm<bf16_t, bf16_t, float>(x, w, acc);
    for(int i = 0; i < m; ++i)
        for(int j = 0; j < n; ++j)
        {
            const auto expected =
                float_to_bf16_rtn_raw(std::max(0.f, acc(i, j) + bf16_to_float(bias(j))));
            if(bit_cast<uint16_t>(y(i, j)) != expected)
            {
                std::cerr << "Y[" << i << "," << j << "] expected " << bf16_to_float_raw(expected)
                          << ", got " << bf16_to_float(y(i, j)) << '\n';
                return 1;
            }
        }
    std::cout << "All BF16 output bits match\n";
    return 0;
}

} // namespace gemm_bias_relu
