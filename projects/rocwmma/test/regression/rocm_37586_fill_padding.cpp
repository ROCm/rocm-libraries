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
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 *******************************************************************************/

// Regression test for ROCM-37586
//
// Bug: When FragK is smaller than the K of the mma block (e.g., 16x16x6 f16 padded to
//      16x16x8), fill_fragment on matrix_a and matrix_b also wrote the value into the
//      K padding. mma_sync multiplies and adds the padding, so A x B + C used the padded
//      K, e.g., 11 instead of 9 for A = B = 1, C = 3 at 16x16x6 f16 on gfx942.
// Fix: fill_fragment on padded matrix_a and matrix_b keeps the padding at 0, like
//      load_matrix_sync does.
//
// A padded product is 0 if just one operand has zero padding, so each operand is
// checked on its own:
// - FillLoad: a filled fragment holds the same elements, including the padding, as the
//   fragment loaded from a matrix of the fill value.
// - FillStore: a filled fragment stored with mem_row_major and mem_col_major writes the
//   value to each element. If the fragment layout differs from the store layout, the
//   store reorders the elements, so a 0 in the wrong place would be stored.
// - FillMma: mma_sync gives value_a x value_b x K + C with both operands filled (the
//   bug report), and with one operand filled and the other set to the value in all
//   elements, including its padding.
//
// Fragments without a data layout (void) are filled through a row_major (matrix_a) or
// col_major (matrix_b) fragment, which is then converted. These conversions need the
// fix for ROCM-36489: before it, void matrix_a and matrix_b fragments had no register
// layout for most sizes, and the conversions returned their input unchanged. The void
// cases are skipped if the fragment has no conversions from and to row_major and
// col_major.
//
// The tests skip sizes the current device does not support.

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <rocwmma/rocwmma.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <type_traits>
#include <vector>

namespace
{
    using namespace rocwmma;

    template <typename InputT, typename ComputeT, uint32_t M, uint32_t N, uint32_t K>
    constexpr bool selectsSupportedOp()
    {
        using FragA = fragment<matrix_a, M, N, K, InputT, row_major>;
        using FragB = fragment<matrix_b, M, N, K, InputT, col_major>;
        using FragC = fragment<accumulator, M, N, K, ComputeT>;
        using Mma   = typename MmaConfig<FragA, FragB, FragC, FragC>::Mma;
        return MmaTraits<typename Mma::SelectedOp>::is_supported;
    }

    // Whether the current target supports the size. The operand types are tested first
    // with a fragment that needs no padding.
    template <typename InputT, typename ComputeT, uint32_t M, uint32_t N, uint32_t K>
    constexpr bool isSupported()
    {
        if constexpr(ROCWMMA_DEVICE_COMPILE)
        {
            if constexpr(selectsSupportedOp<InputT, ComputeT, 16u, 16u, 64u>())
            {
                return selectsSupportedOp<InputT, ComputeT, M, N, K>();
            }
        }
        return false;
    }

    template <typename FragT>
    using FragmentLayoutOf = typename GetIOConfig_t<FragT>::IOLayout::FragmentLayout;

    // Whether the register layout of the fragment converts from and to the row_major and
    // col_major fragments. fill_fragment, and the load and store functions with a run-time
    // layout, convert void fragments.
    template <typename FragT>
    constexpr bool hasLayoutConversions()
    {
        using Layout    = FragmentLayoutOf<FragT>;
        using RowLayout = FragmentLayoutOf<apply_data_layout_t<FragT, row_major>>;
        using ColLayout = FragmentLayoutOf<apply_data_layout_t<FragT, col_major>>;
        return (is_layout_same_v<Layout, RowLayout> || is_layout_orthogonal_v<Layout, RowLayout>)
               && (is_layout_same_v<Layout, ColLayout>
                   || is_layout_orthogonal_v<Layout, ColLayout>);
    }

    enum Status : uint32_t
    {
        NotSupported  = 0u, // The current target does not support the size
        Ran           = 1u,
        NoConversions = 2u, // void fragment without conversions (see hasLayoutConversions)
    };

    struct Result
    {
        uint32_t status;
        uint32_t mismatches;
        uint32_t zeros;
    };

    template <typename MatrixT,
              typename InputT,
              typename ComputeT,
              uint32_t M,
              uint32_t N,
              uint32_t K,
              typename LayoutT>
    constexpr Status runStatus()
    {
        using FragT = fragment<MatrixT, M, N, K, InputT, LayoutT>;
        if constexpr(!isSupported<InputT, ComputeT, M, N, K>())
        {
            return NotSupported;
        }
        else if constexpr(is_same_v<LayoutT, void> && !hasLayoutConversions<FragT>())
        {
            return NoConversions;
        }
        else
        {
            return Ran;
        }
    }

    // Fills a fragment, loads the same fragment from a matrix of the value, and counts
    // the elements that differ, including the padding. Also counts the zeros of the
    // loaded fragment, which are its padding.
    template <typename MatrixT,
              typename InputT,
              typename ComputeT,
              uint32_t M,
              uint32_t N,
              uint32_t K,
              typename LayoutT>
    __global__ void fillLoadKernel(
        InputT value, InputT const* data, uint32_t ldm, layout_t layout, Result* result)
    {
        constexpr Status status = runStatus<MatrixT, InputT, ComputeT, M, N, K, LayoutT>();
        if constexpr(status == Ran)
        {
            fragment<MatrixT, M, N, K, InputT, LayoutT> filled;
            fragment<MatrixT, M, N, K, InputT, LayoutT> loaded;
            fill_fragment(filled, value);
            if constexpr(is_same_v<LayoutT, void>)
            {
                load_matrix_sync(loaded, data, ldm, layout);
            }
            else
            {
                load_matrix_sync(loaded, data, ldm);
            }

            uint32_t mismatches = 0u;
            uint32_t zeros      = 0u;
            for(uint32_t i = 0u; i < filled.num_elements; ++i)
            {
                mismatches += filled.x[i] != loaded.x[i] ? 1u : 0u;
                zeros += loaded.x[i] == static_cast<InputT>(0) ? 1u : 0u;
            }
            atomicAdd(&result->mismatches, mismatches);
            atomicAdd(&result->zeros, zeros);
        }
        if(threadIdx.x == 0u)
        {
            result->status = status;
        }
    }

    // Fills a fragment and stores it with a run-time layout.
    template <typename MatrixT,
              typename InputT,
              typename ComputeT,
              uint32_t M,
              uint32_t N,
              uint32_t K,
              typename LayoutT>
    __global__ void
        fillStoreKernel(InputT value, InputT* data, uint32_t ldm, layout_t layout, Result* result)
    {
        constexpr Status status = runStatus<MatrixT, InputT, ComputeT, M, N, K, LayoutT>();
        if constexpr(status == Ran)
        {
            fragment<MatrixT, M, N, K, InputT, LayoutT> frag;
            fill_fragment(frag, value);
            store_matrix_sync(data, frag, ldm, layout);
        }
        if(threadIdx.x == 0u)
        {
            result->status = status;
        }
    }

    // fill_fragment, or set all elements to the value, including the padding.
    template <bool Fill, typename FragT, typename DataT>
    __device__ void fillOrSetAll(FragT& frag, DataT value)
    {
        if constexpr(Fill)
        {
            fill_fragment(frag, value);
        }
        else
        {
            for(uint32_t i = 0u; i < frag.num_elements; ++i)
            {
                frag.x[i] = value;
            }
        }
    }

    // D = A x B + C with A and B filled or set to a value, and C and D row major (M x N).
    template <typename InputT,
              typename ComputeT,
              uint32_t M,
              uint32_t N,
              uint32_t K,
              typename LayoutA,
              typename LayoutB,
              bool FillA,
              bool FillB>
    __global__ void fillMmaKernel(InputT valueA, InputT valueB, ComputeT* c, Result* result)
    {
        constexpr Status status = isSupported<InputT, ComputeT, M, N, K>() ? Ran : NotSupported;
        if constexpr(status == Ran)
        {
            fragment<matrix_a, M, N, K, InputT, LayoutA> fragA;
            fragment<matrix_b, M, N, K, InputT, LayoutB> fragB;
            fragment<accumulator, M, N, K, ComputeT>     fragC;
            fillOrSetAll<FillA>(fragA, valueA);
            fillOrSetAll<FillB>(fragB, valueB);
            load_matrix_sync(fragC, c, N, mem_row_major);
            mma_sync(fragC, fragA, fragB, fragC);
            store_matrix_sync(c, fragC, N, mem_row_major);
        }
        if(threadIdx.x == 0u)
        {
            result->status = status;
        }
    }

    template <typename InputT, typename ComputeT, uint32_t M, uint32_t N, uint32_t K>
    __global__ void supportKernel(Result* result)
    {
        if(threadIdx.x == 0u)
        {
            result->status = isSupported<InputT, ComputeT, M, N, K>() ? Ran : NotSupported;
        }
    }

    template <typename T>
    struct DeviceBuffer
    {
        explicit DeviceBuffer(std::vector<T> const& host)
            : size(host.size())
        {
            if(hipMalloc(&ptr, size * sizeof(T)) != hipSuccess
               || hipMemcpy(ptr, host.data(), size * sizeof(T), hipMemcpyHostToDevice)
                      != hipSuccess)
            {
                ADD_FAILURE() << "device allocation or copy failed";
            }
        }
        ~DeviceBuffer()
        {
            EXPECT_EQ(hipFree(ptr), hipSuccess);
        }
        std::vector<T> read() const
        {
            std::vector<T> host(size);
            EXPECT_EQ(hipMemcpy(host.data(), ptr, size * sizeof(T), hipMemcpyDeviceToHost),
                      hipSuccess);
            return host;
        }

        T*     ptr = nullptr;
        size_t size;
    };

    char const* layoutName(layout_t layout)
    {
        return layout == mem_row_major ? "mem_row_major" : "mem_col_major";
    }

    template <typename LayoutT>
    char const* layoutName()
    {
        return is_same_v<LayoutT, row_major>   ? "row_major"
               : is_same_v<LayoutT, col_major> ? "col_major"
                                               : "void";
    }

    class Rocm37586FillPadding : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            int count = 0;
            if(hipGetDeviceCount(&count) != hipSuccess || count == 0)
                GTEST_SKIP() << "no ROCm-capable device";
            ASSERT_EQ(hipDeviceGetAttribute(&mWarpSize, hipDeviceAttributeWarpSize, 0), hipSuccess);
        }

        // Skip the test if the device supports none of its sizes.
        void skipIfNoneRan()
        {
            if(mSizesRan == 0u)
            {
                GTEST_SKIP() << "no size of this test is supported on this device";
            }
        }

        template <typename Kernel, typename... Args>
        Result launch(Kernel kernel, Args... args)
        {
            DeviceBuffer<Result> result(std::vector<Result>{{NotSupported, 0u, 0u}});
            hipLaunchKernelGGL(kernel, dim3(1), dim3(mWarpSize), 0, 0, args..., result.ptr);
            EXPECT_EQ(hipGetLastError(), hipSuccess);
            EXPECT_EQ(hipDeviceSynchronize(), hipSuccess);
            return result.read()[0];
        }

        // Whether the result is from a case that ran.
        template <uint32_t M, uint32_t N, uint32_t K>
        bool ran(Result const& result, char const* name)
        {
            if(result.status == NoConversions)
            {
                std::cout << M << "x" << N << "x" << K << " " << name
                          << " is skipped: the void fragment has no layout conversions "
                             "(ROCM-36489)\n";
            }
            return result.status == Ran;
        }

        // Rows and columns of the matrix_a (M x K) or matrix_b (K x N) data.
        template <typename MatrixT, uint32_t M, uint32_t N, uint32_t K>
        static constexpr uint32_t rows()
        {
            return is_same_v<MatrixT, matrix_a> ? M : K;
        }
        template <typename MatrixT, uint32_t M, uint32_t N, uint32_t K>
        static constexpr uint32_t cols()
        {
            return is_same_v<MatrixT, matrix_a> ? K : N;
        }

        // Leading dimension of the data: the row (row major) or column (col major) length,
        // plus a gap of at least 3 elements, rounded up to a multiple of 16 bytes. The loads
        // and stores access up to 16 bytes at a time and need that alignment.
        template <typename InputT>
        static constexpr uint32_t leadingDim(uint32_t length)
        {
            constexpr uint32_t MinGap = 3u;
            constexpr uint32_t Align  = 16u / sizeof(InputT);
            return (length + MinGap + Align - 1u) / Align * Align;
        }

        template <typename MatrixT,
                  typename InputT,
                  typename ComputeT,
                  uint32_t M,
                  uint32_t N,
                  uint32_t K,
                  typename LayoutT>
        void runFillLoad(float value, layout_t layout, bool padded)
        {
            constexpr uint32_t Rows   = rows<MatrixT, M, N, K>();
            constexpr uint32_t Cols   = cols<MatrixT, M, N, K>();
            bool const         rowMem = layout == mem_row_major;
            uint32_t const     ldm    = leadingDim<InputT>(rowMem ? Cols : Rows);

            // The value in the matrix, and garbage in the gaps, which the load must not read
            // into the fragment.
            std::vector<InputT> host((rowMem ? Rows : Cols) * ldm, static_cast<InputT>(37.0f));
            for(uint32_t i = 0; i < Rows; ++i)
                for(uint32_t j = 0; j < Cols; ++j)
                    host[rowMem ? i * ldm + j : j * ldm + i] = static_cast<InputT>(value);

            DeviceBuffer<InputT> data(host);
            Result const         result
                = launch(fillLoadKernel<MatrixT, InputT, ComputeT, M, N, K, LayoutT>,
                         static_cast<InputT>(value),
                         static_cast<InputT const*>(data.ptr),
                         ldm,
                         layout);
            if(!ran<M, N, K>(result, layoutName<LayoutT>()))
            {
                return;
            }

            EXPECT_EQ(result.mismatches, 0u)
                << M << "x" << N << "x" << K << " " << layoutName<LayoutT>() << " loaded with "
                << layoutName(layout)
                << ": elements of the filled fragment differ from the loaded fragment";
            // The loaded zeros are the padding. Check that the padded sizes are still padded,
            // so the test checks the padding.
            if(padded)
            {
                EXPECT_GT(result.zeros, 0u) << M << "x" << N << "x" << K << " is not padded";
            }
            else
            {
                EXPECT_EQ(result.zeros, 0u) << M << "x" << N << "x" << K << " is padded";
            }
        }

        template <typename MatrixT,
                  typename InputT,
                  typename ComputeT,
                  uint32_t M,
                  uint32_t N,
                  uint32_t K,
                  typename LayoutT>
        void runFillStore(float value, layout_t layout)
        {
            constexpr uint32_t Rows     = rows<MatrixT, M, N, K>();
            constexpr uint32_t Cols     = cols<MatrixT, M, N, K>();
            bool const         rowMem   = layout == mem_row_major;
            uint32_t const     ldm      = leadingDim<InputT>(rowMem ? Cols : Rows);
            InputT const       sentinel = static_cast<InputT>(-1.0f);

            DeviceBuffer<InputT> data(std::vector<InputT>((rowMem ? Rows : Cols) * ldm, sentinel));
            Result const         result
                = launch(fillStoreKernel<MatrixT, InputT, ComputeT, M, N, K, LayoutT>,
                         static_cast<InputT>(value),
                         data.ptr,
                         ldm,
                         layout);
            if(!ran<M, N, K>(result, layoutName<LayoutT>()))
            {
                return;
            }

            std::vector<InputT> const stored = data.read();
            std::vector<bool>         inMatrix(stored.size(), false);
            uint32_t                  errors = 0u;
            for(uint32_t i = 0; i < Rows; ++i)
                for(uint32_t j = 0; j < Cols; ++j)
                {
                    size_t const idx    = rowMem ? i * ldm + j : j * ldm + i;
                    inMatrix[idx]       = true;
                    double const actual = double(stored[idx]);
                    if(actual != double(value) && errors++ < 8u)
                    {
                        ADD_FAILURE() << M << "x" << N << "x" << K << " " << layoutName<LayoutT>()
                                      << " stored with " << layoutName(layout) << ": row=" << i
                                      << ", col=" << j << ": " << actual << " != " << value;
                    }
                }
            // The padding must not be stored into the gaps.
            for(size_t idx = 0; idx < stored.size(); ++idx)
                if(!inMatrix[idx] && double(stored[idx]) != double(sentinel) && errors++ < 8u)
                {
                    ADD_FAILURE() << M << "x" << N << "x" << K << " " << layoutName<LayoutT>()
                                  << " stored with " << layoutName(layout)
                                  << " wrote outside the matrix at offset " << idx;
                }
            EXPECT_EQ(errors, 0u);
        }

        template <typename InputT,
                  typename ComputeT,
                  uint32_t M,
                  uint32_t N,
                  uint32_t K,
                  typename LayoutA,
                  typename LayoutB,
                  bool FillA,
                  bool FillB>
        void runFillMma(float valueA, float valueB)
        {
            std::vector<ComputeT> c(M * N);
            for(uint32_t i = 0; i < M; ++i)
                for(uint32_t j = 0; j < N; ++j)
                    c[i * N + j] = static_cast<ComputeT>(float((i + j) % 7u));

            DeviceBuffer<ComputeT> devC(c);
            Result const           result
                = launch(fillMmaKernel<InputT, ComputeT, M, N, K, LayoutA, LayoutB, FillA, FillB>,
                         static_cast<InputT>(valueA),
                         static_cast<InputT>(valueB),
                         devC.ptr);
            if(!ran<M, N, K>(result, "mma"))
            {
                return;
            }

            std::vector<ComputeT> const d = devC.read();
            for(uint32_t i = 0; i < M; ++i)
                for(uint32_t j = 0; j < N; ++j)
                {
                    double const expected
                        = double(valueA) * double(valueB) * double(K) + double(c[i * N + j]);
                    // gfx11 f16 and bf16 WMMA results can differ from the exact sum by about one
                    // f32 ulp. The bug added value_a x value_b for each padded K, so this
                    // tolerance still catches it. Integers are exact.
                    double const tolerance = std::is_integral_v<ComputeT>
                                                 ? 0.0
                                                 : 1e-5 * std::max(1.0, std::abs(expected));
                    ASSERT_NEAR(double(d[i * N + j]), expected, tolerance)
                        << M << "x" << N << "x" << K << " A " << layoutName<LayoutA>()
                        << (FillA ? " filled" : " set") << ", B " << layoutName<LayoutB>()
                        << (FillB ? " filled" : " set") << ": row=" << i << ", col=" << j;
                }
        }

        // Runs the fill tests of one operand.
        template <typename MatrixT,
                  typename InputT,
                  typename ComputeT,
                  uint32_t M,
                  uint32_t N,
                  uint32_t K,
                  typename LayoutT>
        void runFillOperand(float value, bool padded)
        {
            if constexpr(is_same_v<LayoutT, void>)
            {
                runFillLoad<MatrixT, InputT, ComputeT, M, N, K, LayoutT>(
                    value, mem_row_major, padded);
                runFillLoad<MatrixT, InputT, ComputeT, M, N, K, LayoutT>(
                    value, mem_col_major, padded);
            }
            else
            {
                runFillLoad<MatrixT, InputT, ComputeT, M, N, K, LayoutT>(
                    value, is_same_v<LayoutT, row_major> ? mem_row_major : mem_col_major, padded);
            }
            runFillStore<MatrixT, InputT, ComputeT, M, N, K, LayoutT>(value, mem_row_major);
            runFillStore<MatrixT, InputT, ComputeT, M, N, K, LayoutT>(value, mem_col_major);
        }

        // Runs all tests of a size.
        template <typename InputT,
                  typename ComputeT,
                  uint32_t M,
                  uint32_t N,
                  uint32_t K,
                  typename LayoutA = row_major,
                  typename LayoutB = col_major>
        void runSize(float valueA, float valueB, bool padded)
        {
            if(launch(supportKernel<InputT, ComputeT, M, N, K>).status != Ran)
            {
                // Skip only this size: the other sizes of the test still run and count.
                std::cout << M << "x" << N << "x" << K << " is not supported on this device\n";
                return;
            }
            ++mSizesRan;

            runFillMma<InputT, ComputeT, M, N, K, LayoutA, LayoutB, true, true>(valueA, valueB);
            runFillMma<InputT, ComputeT, M, N, K, LayoutA, LayoutB, true, false>(valueA, valueB);
            runFillMma<InputT, ComputeT, M, N, K, LayoutA, LayoutB, false, true>(valueA, valueB);

            // WaveSize x WaveSize fragments are the register file size and are not padded
            // (see IOTile), e.g., 32x32x4 float16 is padded on wave64 but not on wave32.
            bool const isPadded = padded
                                  && !(M == static_cast<uint32_t>(mWarpSize)
                                       && N == static_cast<uint32_t>(mWarpSize));

            runFillOperand<matrix_a, InputT, ComputeT, M, N, K, LayoutA>(valueA, isPadded);
            runFillOperand<matrix_b, InputT, ComputeT, M, N, K, LayoutB>(valueB, isPadded);
            runFillOperand<matrix_a, InputT, ComputeT, M, N, K, void>(valueA, isPadded);
            runFillOperand<matrix_b, InputT, ComputeT, M, N, K, void>(valueB, isPadded);
        }

    private:
        int      mWarpSize = 0;
        uint32_t mSizesRan = 0u;
    };
}

TEST_F(Rocm37586FillPadding, Float16)
{
    // Padded K
    runSize<float16_t, float32_t, 16, 16, 6>(2.0f, 3.0f, true);
    runSize<float16_t, float32_t, 16, 16, 6, col_major, row_major>(2.0f, 3.0f, true);
    runSize<float16_t, float32_t, 32, 32, 4>(2.0f, 3.0f, true);
    runSize<float16_t, float32_t, 32, 32, 2>(2.0f, 3.0f, true);
    // Not padded
    runSize<float16_t, float32_t, 16, 16, 16>(2.0f, 3.0f, false);
    skipIfNoneRan();
}

TEST_F(Rocm37586FillPadding, Float32)
{
    runSize<float32_t, float32_t, 16, 16, 2>(1.5f, 2.0f, true);
    runSize<float32_t, float32_t, 16, 16, 1>(1.5f, 2.0f, true);
    skipIfNoneRan();
}

TEST_F(Rocm37586FillPadding, Int8)
{
    runSize<int8_t, int32_t, 16, 16, 12>(2.0f, 3.0f, true);
    runSize<int8_t, int32_t, 16, 16, 12, col_major, row_major>(2.0f, 3.0f, true);
    runSize<int8_t, int32_t, 32, 32, 8>(2.0f, 3.0f, true);
    skipIfNoneRan();
}
