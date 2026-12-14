// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "gemm_bias_relu.hpp"
#include "ck_tile/host/arg_parser.hpp"
#include "ck_tile/host/device_memory.hpp"
#include "ck_tile/host/fill.hpp"
#include "ck_tile/host/reference/reference_gemm.hpp"

int main(int argc, char* argv[])
{
    using namespace ck_tile;
    ArgParser parser;
    parser.insert("m", "1152", "rows of X")
        .insert("n", "12288", "rows of W (multiple of 8)")
        .insert("k", "256", "reduction length (multiple of 8)")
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
    if(m <= 0 || n <= 0 || k <= 0 || n % 8 || k % 8 || warmup < 0 || repeat <= 0)
    {
        parser.print();
        return 1;
    }

    // Small integers and dyadic biases keep FP32 sums exact, independent of reduction order.
    HostTensor<bf16_t> x({m, k}), w({k, n}, {1, k}), bias({n}), y({m, n});
    FillUniformDistributionIntegerValue<bf16_t>{-5, 5, 123}(x);
    FillUniformDistributionIntegerValue<bf16_t>{-5, 5, 456}(w);
    for(int j = 0; j < n; ++j)
        bias(j) = float_to_bf16((j % 31 - 15) * 0.25f);

    DeviceMem dx(x), dw(w), db(bias), dy(y.get_element_space_size_in_bytes());
    const auto ms = gemm_bias_relu::run(dx.GetDeviceBuffer(),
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
