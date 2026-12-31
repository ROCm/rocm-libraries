/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 *
 *******************************************************************************/

// The compiled instances of the KE GEMM kernel and of its split-K final kernel (built for every
// target of GPU_TARGETS) and their host entry points.

#include <type_traits>

#include "device/ke_gemm_kernel.hpp"
#include "ke_gemm.hpp"

namespace hiptensor
{
    namespace ke
    {
        namespace
        {
            template <typename F>
            void byKind(GettKind kind, F&& f)
            {
                switch(kind)
                {
                case GettKind::F16:
                    f(std::integral_constant<int, mma::F16>{});
                    break;
                case GettKind::BF16:
                    f(std::integral_constant<int, mma::BF16>{});
                    break;
                case GettKind::F32:
                    f(std::integral_constant<int, mma::F32>{});
                    break;
                case GettKind::F64:
                    f(std::integral_constant<int, mma::F64>{});
                    break;
                }
            }

            template <typename F>
            void byConfig(int config, F&& f)
            {
                static_assert(kGemmConfigs == 4, "one case per configuration");
                switch(config)
                {
                case 0:
                    f(std::integral_constant<int, 0>{});
                    break;
                case 1:
                    f(std::integral_constant<int, 1>{});
                    break;
                case 2:
                    f(std::integral_constant<int, 2>{});
                    break;
                default:
                    f(std::integral_constant<int, 3>{});
                    break;
                }
            }
        } // namespace

        hipError_t launchGemm(GemmArgs const& args,
                              GemmVariant     variant,
                              uint32_t        tiles,
                              uint32_t        batches,
                              hipStream_t     stream)
        {
            dim3 const blocks(tiles, batches, static_cast<uint32_t>(args.split));
            byKind(variant.kind, [&](auto kind) {
                constexpr int K = decltype(kind)::value;
                byConfig(variant.config, [&](auto config) {
                    constexpr int C = decltype(config)::value;
                    if(variant.idx64)
                    {
                        gemmKernel<K, C, true><<<blocks, dim3(kGemmBlock), 0, stream>>>(args);
                    }
                    else
                    {
                        gemmKernel<K, C, false><<<blocks, dim3(kGemmBlock), 0, stream>>>(args);
                    }
                });
            });
            return hipGetLastError();
        }

        hipError_t launchGemmFinal(GemmArgs const& args,
                                   GemmVariant     variant,
                                   uint32_t        grid,
                                   uint32_t        batches,
                                   hipStream_t     stream)
        {
            dim3 const blocks(grid, batches);
            bool const f64 = variant.kind == GettKind::F64;
            if(variant.idx64)
            {
                f64 ? gemmFinalKernel<double, true><<<blocks, dim3(kGemmBlock), 0, stream>>>(args)
                    : gemmFinalKernel<float, true><<<blocks, dim3(kGemmBlock), 0, stream>>>(args);
            }
            else
            {
                f64 ? gemmFinalKernel<double, false><<<blocks, dim3(kGemmBlock), 0, stream>>>(args)
                    : gemmFinalKernel<float, false><<<blocks, dim3(kGemmBlock), 0, stream>>>(args);
            }
            return hipGetLastError();
        }
    } // namespace ke
} // namespace hiptensor
