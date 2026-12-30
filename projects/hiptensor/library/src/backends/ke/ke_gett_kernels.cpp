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

// The compiled instances of the KE direct contraction kernel (built for every target of
// GPU_TARGETS) and their host entry point.

#include "device/ke_gett_kernel.hpp"
#include "ke_gett.hpp"

namespace hiptensor
{
    namespace ke
    {
        namespace
        {
            template <typename Acc, bool Cplx>
            void launch(GettArgs const& args, bool idx64, dim3 blocks, hipStream_t stream)
            {
                if(idx64)
                {
                    gettKernel<Acc, Cplx, true><<<blocks, dim3(kGettBlock), 0, stream>>>(args);
                }
                else
                {
                    gettKernel<Acc, Cplx, false><<<blocks, dim3(kGettBlock), 0, stream>>>(args);
                }
            }
        } // namespace

        hipError_t launchGett(GettArgs const& args,
                              GettVariant     variant,
                              uint32_t        tiles,
                              uint32_t        batches,
                              hipStream_t     stream)
        {
            dim3 const blocks(tiles, batches);
            if(!variant.complex)
            {
                auto launchKind = [&](auto kind) {
                    constexpr int K = decltype(kind)::value;
                    if(variant.idx64)
                    {
                        gettMmaKernel<K, true><<<blocks, dim3(kGettBlock), 0, stream>>>(args);
                    }
                    else
                    {
                        gettMmaKernel<K, false><<<blocks, dim3(kGettBlock), 0, stream>>>(args);
                    }
                };
                switch(variant.kind)
                {
                case GettKind::F16:
                    launchKind(std::integral_constant<int, mma::F16>{});
                    break;
                case GettKind::BF16:
                    launchKind(std::integral_constant<int, mma::BF16>{});
                    break;
                case GettKind::F32:
                    launchKind(std::integral_constant<int, mma::F32>{});
                    break;
                case GettKind::F64:
                    launchKind(std::integral_constant<int, mma::F64>{});
                    break;
                }
                return hipGetLastError();
            }
            if(variant.f64)
            {
                variant.complex ? launch<double, true>(args, variant.idx64, blocks, stream)
                                : launch<double, false>(args, variant.idx64, blocks, stream);
            }
            else
            {
                variant.complex ? launch<float, true>(args, variant.idx64, blocks, stream)
                                : launch<float, false>(args, variant.idx64, blocks, stream);
            }
            return hipGetLastError();
        }
    } // namespace ke
} // namespace hiptensor
