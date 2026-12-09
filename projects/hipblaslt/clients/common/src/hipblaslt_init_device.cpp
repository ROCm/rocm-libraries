/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2024-2026 Advanced Micro Devices, Inc.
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

#include "hipblaslt_datatype2string.hpp"
#include "hipblaslt_init.hpp"
#include "hipblaslt_ostream.hpp"
#include "hipblaslt_random.hpp"
#include "hipblaslt_test.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt_benchmark/benchmark_stats.hpp>
#include <limits>
#include <omp.h>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace
{
    bool& host_side_fill_kernel_state()
    {
        static bool enable = false;
        return enable;
    }
}

void set_host_side_fill_kernel_state(bool enable)
{
    host_side_fill_kernel_state() = enable;
}

bool host_side_fill_kernel()
{
    return host_side_fill_kernel_state();
}

namespace
{
    bool& ulp_positive_init_state()
    {
        static bool enable = false;
        return enable;
    }
}

void set_ulp_positive_init_state(bool enable)
{
    ulp_positive_init_state() = enable;
}

bool ulp_positive_init()
{
    return ulp_positive_init_state();
}

namespace
{
    struct IntegerExactPatternState
    {
        IntegerExactPattern pattern    = IntegerExactPattern::standard;
        size_t              K          = 0;
        bool                a_k_is_row = false;
    };
    IntegerExactPatternState& integer_exact_pattern_state()
    {
        static thread_local IntegerExactPatternState state;
        return state;
    }
}

bool parse_integer_exact_pattern(const char* name, IntegerExactPattern& pattern)
{
    if(!name || !*name || !strcmp(name, "standard"))
        pattern = IntegerExactPattern::standard;
    else if(!strcmp(name, "ternary"))
        pattern = IntegerExactPattern::ternary;
    else if(!strcmp(name, "sparse_k"))
        pattern = IntegerExactPattern::sparse_k;
    else
        return false;
    return true;
}

void set_integer_exact_pattern_state(IntegerExactPattern pattern, size_t K, bool a_k_is_row)
{
    integer_exact_pattern_state() = {pattern, K, a_k_is_row};
}

template <typename T, typename F>
__global__ void fill_kernel(T* A, size_t size, size_t offset, F f)
{
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < size)
        A[idx + offset] = f(idx + offset);
}

template <typename T, typename F>
void fill_batch(T* A, size_t M, size_t N, size_t lda, size_t stride, size_t batch_count, const F& f)
{
    size_t           size_64   = stride >= lda ? lda * N + size_t(batch_count - 1) * stride : lda * N;
    if constexpr(
        false
#if defined(HIPBLASLT_USE_FP4)
        || std::is_same_v<T, hipblaslt_f4x2>
#endif
#if defined(HIPBLASLT_USE_FP6) && defined(HIPBLASLT_USE_BF6)
        || std::is_same_v<T, hipblaslt_f6x16> || std::is_same_v<T, hipblaslt_bf6x16>
#endif
    )
    {
        using type = T;
        size_64    = size_64 / type::packed_size;
    }
    constexpr size_t c_i32_max = size_t(std::numeric_limits<int32_t>::max());
    if(host_side_fill_kernel())
    {
        for(size_t offset = 0; offset < size_64; offset += c_i32_max)
        {
            size_t size = std::min(size_64 - offset, c_i32_max);
            std::vector<T> h(size);
            for(size_t k = 0; k < size; k++)
                h[k] = f(offset + k);
            CHECK_HIP_ERROR(hipMemcpy(
                A + offset, h.data(), size * sizeof(T), hipMemcpyHostToDevice));
        }
        return;
    }
    for(size_t offset = 0; offset < size_64; offset += c_i32_max)
    {
        size_t size       = std::min(size_64 - offset, c_i32_max);
        size_t block_size = 256;
        size_t grid_size  = (size + block_size - 1) / block_size;
        fill_kernel<<<dim3(grid_size), dim3(block_size), 0, hipStreamDefault>>>(A, size, offset, f);
    }
    CHECK_HIP_ERROR(hipGetLastError());
}

// Rounds a double once to T, to nearest even (FP8 saturating finite values). hip_bfloat16 has no
// double constructor: the double is first rounded to odd in float, which keeps the later float to
// BF16 nearest-even rounding equal to a direct double to BF16 rounding (float has 16 more mantissa
// bits than BF16).
template <typename T>
static T maf_round(double v)
{
    if constexpr(std::is_same_v<T, hip_bfloat16>)
    {
        float f = static_cast<float>(v);
        if(static_cast<double>(f) != v)
        {
            if(std::fabs(static_cast<double>(f)) > std::fabs(v))
                f = std::nextafter(f, 0.0f);
            uint32_t bits;
            std::memcpy(&bits, &f, sizeof(bits));
            bits |= 1u;
            std::memcpy(&f, &bits, sizeof(bits));
        }
        return hip_bfloat16(f);
    }
    else
        return T(v);
}

// The elements a MAF fill may copy: its extent, capped at what testing_matmul allocates for the
// layout (rotating_tensor_elements). A batch stride below lda gets a single lda * N buffer, which
// is shorter than the extent once the interleaved batches reach past column N - 1.
static size_t maf_copy_elements(size_t extent, size_t lda, size_t N, size_t batches, size_t stride)
{
    const int64_t allocated = hipblaslt_bench::rotating_tensor_elements(
        int64_t(lda), int64_t(N), int64_t(batches), int64_t(stride));
    return std::min(extent, size_t(allocated));
}

// MAF1.0 trig data: A = sin(idx), B and C = cos(idx), idx = i + j*M + b*M*N with b the batch
// (batch_index + the batch within this call, so pointer-array batches differ too). The index is
// logical, so ld padding does not shift it; padding cells are set to 0. Values are computed in
// double on the host, like the generateMXInput path, and rounded once to T.
template <typename T>
static void maf1_0_fill_trig(T*       A,
                             size_t   M,
                             size_t   N,
                             size_t   lda,
                             size_t   stride,
                             size_t   batch_count,
                             ABC_dims abc,
                             size_t   batch_index)
{
    if(batch_count == 0 || M == 0 || N == 0)
        return;
    // Same extent as maf2_0_fill_normal below. Stride 0 broadcasts one matrix; any other stride,
    // including one below lda (interleaved batches), has batch_count matrices. Batches that share
    // memory are written in order, so the last one wins. Only the part the caller allocated is
    // copied (maf_copy_elements).
    const size_t   batches = stride != 0 ? batch_count : 1;
    const size_t   extent  = M + lda * (N - 1);
    const size_t   size_64 = extent + (batches - 1) * stride;
    const bool     use_cos = abc != ABC_dims::A;
    const bool     overlap = batches > 1 && stride < extent;
    std::vector<T> h(size_64, T(0.0f));
#pragma omp parallel for collapse(2) if(!overlap)
    for(size_t b = 0; b < batches; b++)
        for(size_t j = 0; j < N; j++)
        {
            const size_t first = (batch_index + b) * M * N + j * M;
            for(size_t i = 0; i < M; i++)
            {
                const double arg = static_cast<double>(first + i);
                h[b * stride + j * lda + i] = maf_round<T>(use_cos ? std::cos(arg) : std::sin(arg));
            }
        }
    CHECK_HIP_ERROR(hipMemcpy(A,
                              h.data(),
                              maf_copy_elements(size_64, lda, N, batches, stride) * sizeof(T),
                              hipMemcpyHostToDevice));
}

// maf2_0 seeding mirrors mxDataGenerator (DataGenerator.hpp) so runs are reproducible: a fixed
// base seed and one std::mt19937 per OpenMP thread seeded seed + tid, using
// min(32, omp_get_max_threads()) threads that each draw a contiguous chunk. A, B, C and each
// pointer-array batch get disjoint seed ranges so their data differ.
constexpr uint32_t kMaf2_0Seed       = 1713573849u; // generateMXInput's fixed seed
constexpr int      kMaf2_0MaxThreads = 32;

static uint32_t maf2_0_seed(ABC_dims abc, size_t batch_index)
{
    constexpr uint32_t num_matrices = 3; // A, B, C
    return kMaf2_0Seed
           + kMaf2_0MaxThreads
                 * (static_cast<uint32_t>(abc) + num_matrices * uint32_t(batch_index));
}

// Fills every element up to the last one used, ld padding between columns and batches included:
// M + lda*(N-1) + (batch_count-1)*stride (stride 0 broadcasts one matrix; a stride below lda
// interleaves the batches). This is the extent TensileLite fills, so both projects draw the same
// data; only the part the caller allocated is copied (maf_copy_elements).
// Values are N(0, 1) drawn in double precision on the host, rounded once to T (maf_round) and
// copied to the device.
template <typename T>
static void maf2_0_fill_normal(
    T* A, size_t M, size_t N, size_t lda, size_t stride, size_t batch_count, uint32_t seed)
{
    if(batch_count == 0 || M == 0 || N == 0)
        return;
    const size_t   size_64 = M + lda * (N - 1) + size_t(batch_count - 1) * stride;
    std::vector<T> h(size_64);
    const int      num_threads = std::min(kMaf2_0MaxThreads, omp_get_max_threads());
#pragma omp parallel num_threads(num_threads)
    {
        std::mt19937                     gen(seed + static_cast<uint32_t>(omp_get_thread_num()));
        std::normal_distribution<double> dist(0.0, 1.0);
#pragma omp for schedule(static)
        for(size_t i = 0; i < size_64; i++)
            h[i] = maf_round<T>(dist(gen));
    }
    const size_t batches = stride != 0 ? batch_count : 1;
    CHECK_HIP_ERROR(hipMemcpy(A,
                              h.data(),
                              maf_copy_elements(size_64, lda, N, batches, stride) * sizeof(T),
                              hipMemcpyHostToDevice));
}

// maf2_1 uses maf2_0's seeding scheme from its own base, 2^30 above maf2_0's, so the two families
// of mt19937(seed + 32 * index + thread) streams never meet.
constexpr uint32_t kMaf2_1Seed = kMaf2_0Seed + 0x40000000u;

static uint32_t maf2_1_seed(ABC_dims abc, size_t batch_index)
{
    return maf2_0_seed(abc, batch_index) - kMaf2_0Seed + kMaf2_1Seed;
}

// Fills every element up to the last one used, ld padding between columns and batches included:
// M + lda*(N-1) + (batch_count-1)*stride (stride 0 broadcasts one matrix; a stride below lda
// interleaves the batches). This is the extent TensileLite fills, so both projects draw the same
// data; only the part the caller allocated is copied (maf_copy_elements). Values are U[-1, 1]
// drawn in double precision on the host, rounded once to T (maf_round) and copied to the device.
template <typename T>
static void maf2_1_fill_uniform(
    T* A, size_t M, size_t N, size_t lda, size_t stride, size_t batch_count, uint32_t seed)
{
    if(batch_count == 0 || M == 0 || N == 0)
        return;
    const size_t   size_64 = M + lda * (N - 1) + size_t(batch_count - 1) * stride;
    std::vector<T> h(size_64);
    const int      num_threads = std::min(kMaf2_0MaxThreads, omp_get_max_threads());
#pragma omp parallel num_threads(num_threads)
    {
        std::mt19937 gen(seed + static_cast<uint32_t>(omp_get_thread_num()));
        std::uniform_real_distribution<double> dist(-1.0, 1.0);
#pragma omp for schedule(static)
        for(size_t i = 0; i < size_64; i++)
            h[i] = maf_round<T>(dist(gen));
    }
    const size_t batches = stride != 0 ? batch_count : 1;
    CHECK_HIP_ERROR(hipMemcpy(A,
                              h.data(),
                              maf_copy_elements(size_64, lda, N, batches, stride) * sizeof(T),
                              hipMemcpyHostToDevice));
}

__host__ __device__ uint32_t pseudo_random_device(size_t idx)
{
    // Numerical Recipes ranqd1, Chapter 7.1, ?An Even Quicker Generator, Eq. 7.1.6. parameters from Knuth and H. W. Lewis
    auto s = idx * 1664525 + 1013904223;
    // Run a few extra iterations to make the generators diverge
    // in case the seeds are still poor (consecutive ints)
    // Marsaglia, G. (2003). "Xorshift RNGs". Journal of Statistical Software. 8 (14). doi:10.18637/jss.v008.i14
    s ^= (s << 13) ^ ( s >> 17) ^ (s << 5);
    s ^= (s << 13) ^ ( s >> 17) ^ (s << 5);
    s ^= (s << 13) ^ ( s >> 17) ^ (s << 5);
    return s;
}

/*! \brief  generate a random number in range [1,2,3,4,5,6,7,8,9,10] */
template <typename T>
__host__ __device__ T random_int(size_t idx)
{
    return T(pseudo_random_device(idx) % 10 + 1.f);
}

/*! \brief  generate a random number in range [-2,-1,0,1,2] */
template <>
__host__ __device__ hipblasLtHalf random_int<hipblasLtHalf>(size_t idx)
{
    return hipblasLtHalf(pseudo_random_device(idx) % 5 - 2.f);
}

/*! \brief  generate a random number in range [-2,-1,0,1,2] */
template <>
__host__ __device__ hip_bfloat16 random_int<hip_bfloat16>(size_t idx)
{
    return hip_bfloat16(pseudo_random_device(idx) % 5 - 2.f);
}

/*! \brief  generate a random number in range [1,2,3] */
template <>
__host__ __device__ int8_t random_int<int8_t>(size_t idx)
{
    return pseudo_random_device(idx) % 3 + 1;
}

/*! \brief  generate a random number in range [0, 1, 2] for integer_exact init */
template <typename T>
__host__ __device__ T small_int_positive(size_t idx)
{
    return T(pseudo_random_device(idx) % 3);
}

template <>
__host__ __device__ hipblasLtHalf small_int_positive<hipblasLtHalf>(size_t idx)
{
    return hipblasLtHalf(pseudo_random_device(idx) % 3);
}

template <>
__host__ __device__ hip_bfloat16 small_int_positive<hip_bfloat16>(size_t idx)
{
    return hip_bfloat16(pseudo_random_device(idx) % 3);
}

template <>
__host__ __device__ int8_t small_int_positive<int8_t>(size_t idx)
{
    return static_cast<int8_t>(pseudo_random_device(idx) % 3);
}

/*! \brief  generate a random number in range [-1, 0, 1] for the ternary integer_exact pattern */
template <typename T>
__host__ __device__ T small_int_ternary(size_t idx)
{
    return T(float(int(pseudo_random_device(idx) % 3) - 1));
}

#if defined(HIPBLASLT_USE_FP4)
/*! \brief  generate a random number in range [-4,-3,-2,-1,0,1,2,3,4] */
template <>
__host__ __device__ hipblaslt_f4x2 random_int<hipblaslt_f4x2>(size_t idx)
{
    auto r0 = static_cast<int>(pseudo_random_device(2 * idx) % 9) - 4;
    auto r1 = static_cast<int>(pseudo_random_device(2 * idx + 1) % 9) - 4;
    return hipblaslt_f4x2(float(r0), float(r1));
}
#endif

#if defined(HIPBLASLT_USE_FP6)
/*! \brief  generate a random number in range [-7, -6, ..., 7] */
template <>
__host__ __device__ hipblaslt_f6x16 random_int<hipblaslt_f6x16>(size_t idx)
{
    using type               = hipblaslt_f6x16;
    int r[type::packed_size] = {0};
    for(size_t i = 0; i < type::packed_size; i++)
    {
        r[i] = static_cast<int>(pseudo_random_device(type::packed_size * idx + i) % 15) - 7;
    }
    return hipblaslt_f6x16(float(r[0]),
                           float(r[1]),
                           float(r[2]),
                           float(r[3]),
                           float(r[4]),
                           float(r[5]),
                           float(r[6]),
                           float(r[7]),
                           float(r[8]),
                           float(r[9]),
                           float(r[10]),
                           float(r[11]),
                           float(r[12]),
                           float(r[13]),
                           float(r[14]),
                           float(r[15]));
}
#endif

#if defined(HIPBLASLT_USE_BF6)
/*! \brief  generate a random number in range [-28, -27, ..., 28] */
template <>
__host__ __device__ hipblaslt_bf6x16 random_int<hipblaslt_bf6x16>(size_t idx)
{
    using type               = hipblaslt_bf6x16;
    int r[type::packed_size] = {0};
    for(size_t i = 0; i < type::packed_size; i++)
    {
        r[i] = static_cast<int>(pseudo_random_device(type::packed_size * idx + i) % 57) - 28;
    }
    return hipblaslt_bf6x16(float(r[0]),
                            float(r[1]),
                            float(r[2]),
                            float(r[3]),
                            float(r[4]),
                            float(r[5]),
                            float(r[6]),
                            float(r[7]),
                            float(r[8]),
                            float(r[9]),
                            float(r[10]),
                            float(r[11]),
                            float(r[12]),
                            float(r[13]),
                            float(r[14]),
                            float(r[15]));
}
#endif

/*! \brief  generate a random number in range [2^-3,2^-2,2^-1,2^0,]2^1,2^2,2^3]] */
template <>
__host__ __device__ hipblaslt_e8 random_int<hipblaslt_e8>(size_t idx)
{
    hipblaslt_e8 val;
    val.data = ((pseudo_random_device(idx) % 7 - 3) + 127);
    return val;
}

/*! \brief  generate a random number in HPL-like [-0.5,0.5] doubles  */
template <typename T>
__host__ __device__ T random_hpl(size_t idx)
{
    auto r = pseudo_random_device(idx);
    return T(double(r) / double(std::numeric_limits<decltype(r)>::max()) - 0.5);
}

/*! \brief  generate a random number in [-6.0,6.0] doubles  */
template <typename T>
__host__ __device__ T random_low_precision(size_t idx)
{
    auto r = pseudo_random_device(idx);
    return T(double(r) / double(std::numeric_limits<decltype(r)>::max()) * 12.0 - 6.0);
}

/*! \brief  generate a random number in [-6.0,6.0] for int8  */
template <>
__host__ __device__ int8_t random_low_precision(size_t idx)
{
    auto r = pseudo_random_device(idx);
    auto v = nearbyint(double(r) / double(std::numeric_limits<decltype(r)>::max()) * 12. - 6.);
    return int8_t(v > 127.f ? 127.f : v < -128.f ? -128.f : v);
}

/*! \brief  generate a random number in [-1.0,1.0] doubles  */
template <>
__host__ __device__ int8_t random_hpl(size_t idx)
{
    auto r = pseudo_random_device(idx);
    auto v = nearbyint(double(r) / double(std::numeric_limits<decltype(r)>::max()) * 2. - 1.);
    return int8_t(v > 127.f ? 127.f : v < -128.f ? -128.f : v);
}

template <typename T>
struct is_std_complex : std::false_type
{
};

template <typename U>
struct is_std_complex<std::complex<U>> : std::true_type
{
};

template <typename T>
struct get_real_type
{
    using type = T; // Default for non-complex types (e.g., float, double)
};

template <typename U>
struct get_real_type<std::complex<U>>
{
    using type = U; // Correctly extracts float or double
};

template <typename T>
using get_real_type_t = typename get_real_type<T>::type;

/*! \brief  generate a random number in [0.,1.0]  */
template <typename T>
__host__ __device__ T uniform_01(size_t idx)
{
    auto r = pseudo_random_device(idx);
    return T(double(r) / double(std::numeric_limits<decltype(r)>::max()));
}

/*! \brief  generate a random number in [0.,1.0]  */
template <>
__host__ __device__ int8_t uniform_01(size_t idx)
{
    auto r = pseudo_random_device(idx);
    auto v = nearbyint(double(r) / double(std::numeric_limits<decltype(r)>::max()));
    return int8_t(v > 127.f ? 127.f : v < -128.f ? -128.f : v);
}

#if defined(HIPBLASLT_USE_FP4)
/*! \brief  generate a random number in HPL-like [-0.5,0.5] doubles  */
template <>
__host__ __device__ hipblaslt_f4x2 random_hpl(size_t idx)
{
    constexpr auto cvt_max_ui32_to_double
        = static_cast<double>(std::numeric_limits<uint32_t>::max());
    auto r0 = static_cast<double>(pseudo_random_device(2 * idx)) / cvt_max_ui32_to_double - 0.5;
    auto r1 = static_cast<double>(pseudo_random_device(2 * idx + 1)) / cvt_max_ui32_to_double - 0.5;
    return hipblaslt_f4x2(r0, r1);
}

template <>
__host__ __device__ hipblaslt_f4x2 random_low_precision(size_t idx)
{
    constexpr auto cvt_max_ui32_to_double
        = static_cast<double>(std::numeric_limits<uint32_t>::max());
    auto r0 = static_cast<double>(pseudo_random_device(2 * idx)) / cvt_max_ui32_to_double * 12.0 - 6.0;
    auto r1 = static_cast<double>(pseudo_random_device(2 * idx + 1)) / cvt_max_ui32_to_double * 12.0 - 6.0;
    return hipblaslt_f4x2(r0, r1);
}
#endif

#if defined(HIPBLASLT_USE_FP6)
/*! \brief  generate a random number in HPL-like [-0.5,0.5] doubles  */
template <>
__host__ __device__ hipblaslt_f6x16 random_hpl(size_t idx)
{
    using type                          = hipblaslt_f6x16;
    double         r[type::packed_size] = {0.0};
    constexpr auto cvt_max_ui32_to_double
        = static_cast<double>(std::numeric_limits<uint32_t>::max());
    for(size_t i = 0; i < type::packed_size; i++)
    {
        r[i] = static_cast<double>(pseudo_random_device(type::packed_size * idx + i))
                   / cvt_max_ui32_to_double
               - 0.5;
    }
    return hipblaslt_f6x16(r[0],
                           r[1],
                           r[2],
                           r[3],
                           r[4],
                           r[5],
                           r[6],
                           r[7],
                           r[8],
                           r[9],
                           r[10],
                           r[11],
                           r[12],
                           r[13],
                           r[14],
                           r[15]);
}

template <>
__host__ __device__ hipblaslt_f6x16 random_low_precision(size_t idx)
{
    using type                          = hipblaslt_f6x16;
    double         r[type::packed_size] = {0.0};
    constexpr auto cvt_max_ui32_to_double
        = static_cast<double>(std::numeric_limits<uint32_t>::max());
    for(size_t i = 0; i < type::packed_size; i++)
    {
        r[i] = static_cast<double>(pseudo_random_device(type::packed_size * idx + i))
                   / cvt_max_ui32_to_double
               * 12.0 - 6.0;
    }
    return hipblaslt_f6x16(r[0],
                           r[1],
                           r[2],
                           r[3],
                           r[4],
                           r[5],
                           r[6],
                           r[7],
                           r[8],
                           r[9],
                           r[10],
                           r[11],
                           r[12],
                           r[13],
                           r[14],
                           r[15]);
}
#endif

#if defined(HIPBLASLT_USE_BF6)
/*! \brief  generate a random number in HPL-like [-0.5,0.5] doubles  */
template <>
__host__ __device__ hipblaslt_bf6x16 random_hpl(size_t idx)
{
    using type                          = hipblaslt_bf6x16;
    double         r[type::packed_size] = {0.0};
    constexpr auto cvt_max_ui32_to_double
        = static_cast<double>(std::numeric_limits<uint32_t>::max());
    for(size_t i = 0; i < type::packed_size; i++)
    {
        r[i] = static_cast<double>(pseudo_random_device(type::packed_size * idx + i))
                   / cvt_max_ui32_to_double
               - 0.5;
    }
    return hipblaslt_bf6x16(r[0],
                            r[1],
                            r[2],
                            r[3],
                            r[4],
                            r[5],
                            r[6],
                            r[7],
                            r[8],
                            r[9],
                            r[10],
                            r[11],
                            r[12],
                            r[13],
                            r[14],
                            r[15]);
}

template <>
__host__ __device__ hipblaslt_bf6x16 random_low_precision(size_t idx)
{
    using type                          = hipblaslt_bf6x16;
    double         r[type::packed_size] = {0.0};
    constexpr auto cvt_max_ui32_to_double
        = static_cast<double>(std::numeric_limits<uint32_t>::max());
    for(size_t i = 0; i < type::packed_size; i++)
    {
        r[i] = static_cast<double>(pseudo_random_device(type::packed_size * idx + i))
                   / cvt_max_ui32_to_double
               * 12.0 - 6.0;
    }
    return hipblaslt_bf6x16(r[0],
                            r[1],
                            r[2],
                            r[3],
                            r[4],
                            r[5],
                            r[6],
                            r[7],
                            r[8],
                            r[9],
                            r[10],
                            r[11],
                            r[12],
                            r[13],
                            r[14],
                            r[15]);
}
#endif

/*! \brief  generate a random number in range [2^-3,2^-2,2^-1,2^0,]2^1,2^2,2^3]] */
template <>
__host__ __device__ hipblaslt_e8 random_hpl<hipblaslt_e8>(size_t idx)
{
    hipblaslt_e8 val;
    val.data = ((pseudo_random_device(idx) % 7 - 3) + 127);
    return val;
}

template <>
__host__ __device__ hipblaslt_e8 random_low_precision<hipblaslt_e8>(size_t idx)
{
    hipblaslt_e8 val;
    val.data = ((pseudo_random_device(idx) % 7 - 3) + 127);
    return val;
}

__host__ __device__ inline double
    trig_float_calc(size_t k, size_t M, size_t N, size_t lda, size_t stride)
{
    constexpr double two_pi = 6.28318530717958647692528676655900576;
    auto b = k / stride;
    auto j = (k - b * stride) / lda;
    auto i = (k - b * stride) - j * lda;
    return fmod(double(i + j * M + b * M * N), two_pi);
}

/*! \brief  generate a float value using trig function (e.g., sin or cos) based on logical 3D index. */
template <typename T, typename Func>
__host__ __device__ T
    trig_float(size_t idx, size_t M, size_t N, size_t lda, size_t stride, Func func)
{

#if defined(HIPBLASLT_USE_FP4)
    if constexpr(std::is_same_v<T, hipblaslt_f4x2>)
        return hipblaslt_f4x2(func(trig_float_calc(2 * idx, M, N, lda, stride)), func(trig_float_calc(2 * idx + 1, M, N, lda, stride)));
    else
#endif
#if defined(HIPBLASLT_USE_FP6) && defined(HIPBLASLT_USE_BF6)
    if constexpr(std::is_same_v<T, hipblaslt_f6x16> || std::is_same_v<T, hipblaslt_bf6x16>)
    {
        using type = T;
        return T(func(trig_float_calc(type::packed_size * idx, M, N, lda, stride)),
                 func(trig_float_calc(type::packed_size * idx + 1, M, N, lda, stride)),
                 func(trig_float_calc(type::packed_size * idx + 2, M, N, lda, stride)),
                 func(trig_float_calc(type::packed_size * idx + 3, M, N, lda, stride)),
                 func(trig_float_calc(type::packed_size * idx + 4, M, N, lda, stride)),
                 func(trig_float_calc(type::packed_size * idx + 5, M, N, lda, stride)),
                 func(trig_float_calc(type::packed_size * idx + 6, M, N, lda, stride)),
                 func(trig_float_calc(type::packed_size * idx + 7, M, N, lda, stride)),
                 func(trig_float_calc(type::packed_size * idx + 8, M, N, lda, stride)),
                 func(trig_float_calc(type::packed_size * idx + 9, M, N, lda, stride)),
                 func(trig_float_calc(type::packed_size * idx + 10, M, N, lda, stride)),
                 func(trig_float_calc(type::packed_size * idx + 11, M, N, lda, stride)),
                 func(trig_float_calc(type::packed_size * idx + 12, M, N, lda, stride)),
                 func(trig_float_calc(type::packed_size * idx + 13, M, N, lda, stride)),
                 func(trig_float_calc(type::packed_size * idx + 14, M, N, lda, stride)),
                 func(trig_float_calc(type::packed_size * idx + 15, M, N, lda, stride)));
    }
    else
#endif
        return T(func(trig_float_calc(idx, M, N, lda, stride)));
}

template <typename T>
__host__ __device__ T norm_dist(uint32_t base_seed, size_t idx)
{
    hipblaslt_norm_dist::XorwowState state;
    hipblaslt_norm_dist::init_xorwow(&state, base_seed + idx); // Unique seed per thread
    return T(hipblaslt_norm_dist::box_muller_normal(&state));
}

#if defined(HIPBLASLT_USE_FP4)
template <>
__host__ __device__ hipblaslt_f4x2 norm_dist(uint32_t base_seed, size_t idx)
{
    float r0 = norm_dist<float>(base_seed, 2 * idx);
    float r1 = norm_dist<float>(base_seed, 2 * idx + 1);
    return hipblaslt_f4x2(r0, r1);
}
#endif

#if defined(HIPBLASLT_USE_FP6)
template <>
__host__ __device__ hipblaslt_f6x16 norm_dist(uint32_t base_seed, size_t idx)
{
    using type                 = hipblaslt_f6x16;
    float r[type::packed_size] = {0.f};
    for(size_t i = 0; i < type::packed_size; i++)
    {
        r[i] = norm_dist<float>(base_seed, type::packed_size * idx + i);
    }
    return hipblaslt_f6x16(r[0],
                           r[1],
                           r[2],
                           r[3],
                           r[4],
                           r[5],
                           r[6],
                           r[7],
                           r[8],
                           r[9],
                           r[10],
                           r[11],
                           r[12],
                           r[13],
                           r[14],
                           r[15]);
}
#endif

#if defined(HIPBLASLT_USE_BF6)
template <>
__host__ __device__ hipblaslt_bf6x16 norm_dist(uint32_t base_seed, size_t idx)
{
    using type                 = hipblaslt_bf6x16;
    float r[type::packed_size] = {0.f};
    for(size_t i = 0; i < type::packed_size; i++)
    {
        r[i] = norm_dist<float>(base_seed, type::packed_size * idx + i);
    }
    return hipblaslt_bf6x16(r[0],
                            r[1],
                            r[2],
                            r[3],
                            r[4],
                            r[5],
                            r[6],
                            r[7],
                            r[8],
                            r[9],
                            r[10],
                            r[11],
                            r[12],
                            r[13],
                            r[14],
                            r[15]);
}
#endif

/*! \brief Return |v| for ULP positive-only init. Packed fp4/fp6 and scale
 *  (e8/e5m3) types are left unchanged; every other scalar keeps its exact
 *  value (only the sign bit is flipped via negate when negative). */
template <typename T>
__host__ __device__ inline T force_positive_scalar(T v)
{
    if constexpr(
        false
#if defined(HIPBLASLT_USE_FP4)
        || std::is_same_v<T, hipblaslt_f4x2>
#endif
#if defined(HIPBLASLT_USE_FP6) && defined(HIPBLASLT_USE_BF6)
        || std::is_same_v<T, hipblaslt_f6x16> || std::is_same_v<T, hipblaslt_bf6x16>
#endif
        || std::is_same_v<T, hipblaslt_e8> || std::is_same_v<T, hipblaslt_e5m3>)
    {
        return v;
    }
    else
    {
        return (static_cast<float>(v) < 0.f) ? negate(v) : v;
    }
}

template <typename T>
void hipblaslt_init_device(ABC_dims                 abc,
                           hipblaslt_initialization init,
                           bool                     is_nan,
                           T*                       A,
                           size_t                   M,
                           size_t                   N,
                           size_t                   lda,
                           size_t                   stride,
                           size_t                   batch_count,
                           int                      norm_dist_one_special_type = -1,
                           size_t                   batch_index                = 0)
{
    using T_real = get_real_type_t<T>;

    // ULP validation: force hpl / trig_float inputs positive so the reference
    // dot products do not cancel toward zero (see set_ulp_positive_init_state).
    const bool positive_only = ulp_positive_init()
                               && (init == hipblaslt_initialization::hpl
                                   || init == hipblaslt_initialization::trig_float);

    // Helper to construct std::complex types from two real components
    auto make_std_complex = [] __device__ __host__ (T_real r, T_real i) -> T {
        if constexpr(std::is_same_v<T, std::complex<float>>)
            return std::complex<float>(r, i);
        else if constexpr(std::is_same_v<T, std::complex<double>>)
            return std::complex<double>(r, i);
        else
            return T(r);
    };

    if(is_nan)
    {
        if constexpr(
            false
#if defined(HIPBLASLT_USE_FP4)
            || std::is_same_v<T, hipblaslt_f4x2>
#endif
#if defined(HIPBLASLT_USE_FP6) && defined(HIPBLASLT_USE_BF6)
            || std::is_same_v<T, hipblaslt_f6x16>
            || std::is_same_v<T, hipblaslt_bf6x16>
#endif
            || std::is_same_v<T, hipblaslt_e8>
            || std::is_same_v<T, hipblaslt_e5m3>)
        {
            hipblaslt_cerr << "No support nan for HIP_R_4F_E2M1 and HIP_R_6F_E2M3 and "
                              "HIP_R_6F_E3M2 in hipblaslt_init_device"
                           << std::endl;
        }
        else
        {
            std::array<T, 100> rand_nans;
            for(auto& r : rand_nans)
            {
                if constexpr(is_std_complex<T>::value)
                  r = make_std_complex(static_cast<T_real>(hipblaslt_nan_rng()),
                                     static_cast<T_real>(hipblaslt_nan_rng()));
                else
                  r = T(hipblaslt_nan_rng());
            }
            fill_batch(A, M, N, lda, stride, batch_count, [rand_nans] __host__ __device__ (size_t idx) -> T {
                return rand_nans[pseudo_random_device(idx) % rand_nans.size()];
            });
        }
    }
    else
    {
        switch(init)
        {
        case hipblaslt_initialization::rand_int:
            if(abc == ABC_dims::A || abc == ABC_dims::C)
            {
                if constexpr(is_std_complex<T>::value)
                    fill_batch(A, M, N, lda, stride, batch_count, [make_std_complex] __host__ __device__ (size_t idx) -> T {
                        return make_std_complex(random_int<T_real>(idx), random_int<T_real>(idx + 1000000) );
                    });
                else
                fill_batch(A, M, N, lda, stride, batch_count, [] __host__ __device__ (size_t idx) -> T {
                        return random_int<T>(idx);
                });
            }
            else if(abc == ABC_dims::B)
            {
                if constexpr(is_std_complex<T>::value)
                {
                if(stride >= lda)
                {
                    stride = std::max(lda * N, stride);
                    fill_batch(A, M, N, lda, stride, batch_count, [stride, lda, make_std_complex](size_t idx) -> T {
                        auto b     = idx / stride;
                        auto j     = (idx - b * stride) / lda;
                        auto i     = (idx - b * stride) - j * lda;
                        auto real_val = random_int<T_real>(idx);
                        auto imag_val = random_int<T_real>(idx + 1000000); // Offset for different seed
                        auto complex_val = make_std_complex(real_val, imag_val);
                        return (i ^ j) & 1 ? complex_val : negate(complex_val);
                    });
                }
                else
                {
                    fill_batch(A, M, N, lda, stride, batch_count, [stride, lda, make_std_complex](size_t idx) -> T {
                        auto j     = idx / lda;
                        auto b     = (idx - j * lda) / stride;
                        auto i     = (idx - j * lda) - b * stride;
                        auto real_val = random_int<T_real>(idx);
                        auto imag_val = random_int<T_real>(idx + 1000000); // Offset for different seed
                        auto complex_val = make_std_complex(real_val, imag_val);
                        return (i ^ j) & 1 ? complex_val : negate(complex_val);
                    });
                }
                }
                else{
                if(stride >= lda)
                {
                    stride = std::max(lda * N, stride);
                    fill_batch(A, M, N, lda, stride, batch_count, [stride, lda] __host__ __device__ (size_t idx) -> T {
                        auto b     = idx / stride;
                        auto j     = (idx - b * stride) / lda;
                        auto i     = (idx - b * stride) - j * lda;
                        auto value = random_int<T>(idx);
                        return (i ^ j) & 1 ? value : negate(value);
                    });
                }
                else
                {
                    fill_batch(A, M, N, lda, stride, batch_count, [stride, lda] __host__ __device__ (size_t idx) -> T {
                        auto j     = idx / lda;
                        auto b     = (idx - j * lda) / stride;
                        auto i     = (idx - j * lda) - b * stride;
                        auto value = random_int<T>(idx);
                        return (i ^ j) & 1 ? value : negate(value);
                    });
                }
                } 
            }
            break;
        case hipblaslt_initialization::trig_float:
            if constexpr(is_std_complex<T>::value)
            {
                if(stride >= lda)
            {
                stride = std::max(lda * N, stride);
                    fill_batch(
                        A, M, N, lda, stride, batch_count, [M, N, stride, lda, make_std_complex, positive_only] __host__ __device__ (size_t idx) -> T {
                            auto b = idx / stride;
                            auto j = (idx - b * stride) / lda;
                            auto i = (idx - b * stride) - j * lda;
                            auto arg = double(i + j * M + b * M * N);
                            auto real_val = sin(random_int<T_real>(arg));
                            auto imag_val = cos(random_int<T_real>(arg + 1000000));
                            if(positive_only)
                            {
                                real_val = fabs(real_val);
                                imag_val = fabs(imag_val);
                            }
                            auto complex_val = make_std_complex(real_val, imag_val);
                            return complex_val;
                        });
            }
            else
            {
                    fill_batch(
                        A, M, N, lda, stride, batch_count, [M, N, stride, lda, make_std_complex, positive_only] __host__ __device__ (size_t idx) -> T {
                            auto j = idx / lda;
                            auto b = (idx - j * lda) / stride;
                            auto i = (idx - j * lda) - b * stride;
                            auto arg = double(i + j * M + b * M * N);
                            auto real_val = sin(random_int<T_real>(arg));
                            auto imag_val = cos(random_int<T_real>(arg + 1000000));
                            if(positive_only)
                            {
                                real_val = fabs(real_val);
                                imag_val = fabs(imag_val);
                            }
                            auto complex_val = make_std_complex(real_val, imag_val);
                            return complex_val;
                        });
            }
            }
            else
            {
                if(stride >= lda)
            {
                stride = std::max(lda * N, stride);
                    fill_batch(
                        A, M, N, lda, stride, batch_count, [M, N, stride, abc, lda, positive_only] __host__ __device__ (size_t idx) -> T {
                            auto b = idx / stride;
                            auto j = (idx - b * stride) / lda;
                            auto i = (idx - b * stride) - j * lda;
                            auto arg = double(i + j * M + b * M * N);
                            auto val = (abc == ABC_dims::B) ? cos(arg) : sin(arg);
                            return T(positive_only ? fabs(val) : val);
                        });
            }
            else
            {
                    fill_batch(
                        A, M, N, lda, stride, batch_count, [M, N, stride, abc, lda, positive_only] __host__ __device__ (size_t idx) -> T {
                            auto j = idx / lda;
                            auto b = (idx - j * lda) / stride;
                            auto i = (idx - j * lda) - b * stride;
                            auto arg = double(i + j * M + b * M * N);
                            auto val = (abc == ABC_dims::B) ? cos(arg) : sin(arg);
                            return T(positive_only ? fabs(val) : val);
                        });
            }
            }
            break;
        case hipblaslt_initialization::hpl:
            if constexpr(is_std_complex<T>::value)
                fill_batch(A, M, N, lda, stride, batch_count, [make_std_complex, positive_only] __host__ __device__ (size_t idx) -> T {
                    auto real_val = random_hpl<T_real>(idx);
                    auto imag_val = random_hpl<T_real>(idx + 1000000);
                    if(positive_only)
                    {
                        real_val = fabs(real_val);
                        imag_val = fabs(imag_val);
                    }
                    return make_std_complex(real_val, imag_val);
                });
            else
            fill_batch(A, M, N, lda, stride, batch_count, [positive_only] __host__ __device__ (size_t idx) -> T {
                auto value = random_hpl<T>(idx);
                return positive_only ? force_positive_scalar<T>(value) : value;
            });
            break;
        case hipblaslt_initialization::uniform_low_precision:
            fill_batch(A, M, N, lda, stride, batch_count, [] __host__ __device__ (size_t idx) -> T {
                return random_low_precision<T>(idx);
            });
            break;
        case hipblaslt_initialization::special:
            if(abc == ABC_dims::A)
                fill_batch(A, M, N, lda, stride, batch_count, [] __host__ __device__ (size_t idx) -> T {
                    return T(hipblasLtHalf(65280.0));
                });
            else if(abc == ABC_dims::B)
                fill_batch(A, M, N, lda, stride, batch_count, [] __host__ __device__ (size_t idx) -> T {
                    return T(hipblasLtHalf(0.0000607967376708984375));
                });
            else if(abc == ABC_dims::C)
                fill_batch(A, M, N, lda, stride, batch_count, [] __host__ __device__ (size_t idx) -> T {
                    return T(pseudo_random_device(idx) % 10 + 1.f);
                });
            break;
        case hipblaslt_initialization::zero:
            if constexpr(is_std_complex<T>::value)
                fill_batch(A, M, N, lda, stride, batch_count, [make_std_complex] __host__ __device__ (size_t idx) -> T { 
                    return make_std_complex(T_real(0), T_real(0));
                });
            else
            fill_batch(A, M, N, lda, stride, batch_count, [] __host__ __device__ (size_t idx) -> T {
                if constexpr(
                    false
#if defined(HIPBLASLT_USE_FP4)
                    || std::is_same_v<T, hipblaslt_f4x2>
#endif
#if defined(HIPBLASLT_USE_FP6) && defined(HIPBLASLT_USE_BF6)
                    || std::is_same_v<T, hipblaslt_f6x16> || std::is_same_v<T, hipblaslt_bf6x16>
#endif
                )
                    return T(0.f);
                else
                    return T(0);
            });
            break;
        case hipblaslt_initialization::norm_dist:
            {
                std::random_device rd;
                auto base_seed = rd(); // Get a random seed for each run
                fill_batch(A, M, N, lda, stride, batch_count, [base_seed] __host__ __device__ (size_t idx) -> T {
                               return norm_dist<T>(base_seed, idx);
                           });
                break;
            }
        case hipblaslt_initialization::norm_dist_one_special:
            if constexpr(std::is_floating_point_v<T> || std::is_same_v<T, hipblasLtHalf>
                         || std::is_same_v<T, hip_bfloat16>)
            {
                constexpr unsigned int kNormDistOneSpecialSeed = 12345u;
                // Match integer_exact B / fp16_accumulator_probe B: stride==0 means packed batches;
                // fill_batch must see a non-zero stride spanning each slab so special_idx and the
                // Gaussian fill cover the full strided buffer (see testing_matmul.hpp size_*).
                size_t effective_stride = stride ? std::max(stride, lda * N) : lda * N;
                size_t size_64            = effective_stride >= lda
                                 ? lda * N + size_t(batch_count - 1) * effective_stride
                                 : lda * N;
                if(size_64 == 0)
                {
                    break;
                }
                unsigned int s           = kNormDistOneSpecialSeed * 1103515245u + 12345u;
                size_t       special_idx = size_t(s) % size_64;
                s                        = s * 1103515245u + 12345u;
                int special_type         = (norm_dist_one_special_type >= 0 && norm_dist_one_special_type <= 2)
                                   ? norm_dist_one_special_type
                                   : int(s >> 16) % 3;
                float special_val        = (special_type == 0)   ? std::numeric_limits<float>::infinity()
                                    : (special_type == 1) ? -std::numeric_limits<float>::infinity()
                                                          : std::numeric_limits<float>::quiet_NaN();
                T special_T = T(special_val);
                fill_batch(A, M, N, lda, effective_stride, batch_count,
                           [base_seed = kNormDistOneSpecialSeed, special_idx, special_T] __host__ __device__(
                               size_t idx) -> T {
                               if(idx == special_idx)
                                   return special_T;
                               hipblaslt_norm_dist::XorwowState state;
                               hipblaslt_norm_dist::init_xorwow(&state, base_seed + idx);
                               return T(hipblaslt_norm_dist::box_muller_normal(&state));
                           });
                CHECK_HIP_ERROR(hipDeviceSynchronize());
            }
            else
            {
                hipblaslt_cerr << "hipblaslt_init_device: norm_dist_one_special only supported for "
                                  "floating-point types"
                               << std::endl;
            }
            break;
        case hipblaslt_initialization::maf1_0:
            if constexpr(std::is_same_v<T, double> || std::is_same_v<T, float>
                         || std::is_same_v<T, hipblasLtHalf> || std::is_same_v<T, hip_bfloat16>
#if HIP_FP8_TYPE_OCP
                         || std::is_same_v<T, hipblaslt_f8> || std::is_same_v<T, hipblaslt_bf8>
#endif
#if HIP_FP8_TYPE_FNUZ
                         || std::is_same_v<T, hipblaslt_f8_fnuz>
                         || std::is_same_v<T, hipblaslt_bf8_fnuz>
#endif
                         )
                maf1_0_fill_trig(A, M, N, lda, stride, batch_count, abc, batch_index);
            else
                throw std::invalid_argument(
                    "hipblaslt_init_device: maf1_0 is not supported for this data type yet");
            break;
        // maf2_0_unit_scale only changes block-scaled (MX) operands, which go through
        // generateMXInput; every other operand is filled as maf2_0.
        case hipblaslt_initialization::maf2_0:
        case hipblaslt_initialization::maf2_0_unit_scale:
            if constexpr(std::is_same_v<T, double> || std::is_same_v<T, float>
                         || std::is_same_v<T, hipblasLtHalf> || std::is_same_v<T, hip_bfloat16>
#if HIP_FP8_TYPE_OCP
                         || std::is_same_v<T, hipblaslt_f8> || std::is_same_v<T, hipblaslt_bf8>
#endif
#if HIP_FP8_TYPE_FNUZ
                         || std::is_same_v<T, hipblaslt_f8_fnuz>
                         || std::is_same_v<T, hipblaslt_bf8_fnuz>
#endif
                         )
                maf2_0_fill_normal(
                    A, M, N, lda, stride, batch_count, maf2_0_seed(abc, batch_index));
            else
                throw std::invalid_argument(
                    "hipblaslt_init_device: maf2_0 is not supported for this data type yet");
            break;
        case hipblaslt_initialization::maf2_1:
            if constexpr(std::is_same_v<T, double> || std::is_same_v<T, float>
                         || std::is_same_v<T, hipblasLtHalf> || std::is_same_v<T, hip_bfloat16>
#if HIP_FP8_TYPE_OCP
                         || std::is_same_v<T, hipblaslt_f8> || std::is_same_v<T, hipblaslt_bf8>
#endif
#if HIP_FP8_TYPE_FNUZ
                         || std::is_same_v<T, hipblaslt_f8_fnuz>
                         || std::is_same_v<T, hipblaslt_bf8_fnuz>
#endif
                         )
                maf2_1_fill_uniform(
                    A, M, N, lda, stride, batch_count, maf2_1_seed(abc, batch_index));
            else
                throw std::invalid_argument(
                    "hipblaslt_init_device: maf2_1 is not supported for this data type yet");
            break;
        case hipblaslt_initialization::uniform_01:
            fill_batch(A, M, N, lda, stride, batch_count, [] __host__ __device__ (size_t idx) -> T {
                return uniform_01<T>(idx);
            });
            break;
        case hipblaslt_initialization::integer_exact:
        {
            // A and C: [0,1,2] (C with beta); B: checkerboard ±[0,1,2]. The ternary and sparse_k
            // patterns are described with IntegerExactPattern in hipblaslt_init.hpp.
            const IntegerExactPatternState pat = integer_exact_pattern_state();
            if(pat.pattern == IntegerExactPattern::ternary)
            {
                // B's PRNG offset keeps its values independent of A's.
                const size_t offset = abc == ABC_dims::B ? 1000003 : 0;
                fill_batch(A,
                           M,
                           N,
                           lda,
                           stride,
                           batch_count,
                           [offset] __host__ __device__(size_t idx) -> T {
                               return small_int_ternary<T>(idx + offset);
                           });
            }
            else if(abc == ABC_dims::A && pat.pattern == IntegerExactPattern::sparse_k)
            {
                // A stride of 0 means packed batches. Any other stride is the allocation's layout,
                // which must not be widened: overlapping batches would be written past the end.
                const size_t fill_stride  = stride ? stride : lda * N;
                const size_t index_stride = std::max(fill_stride, lda * N);
                const size_t K            = pat.K;
                const bool   k_is_row     = pat.a_k_is_row;
                fill_batch(A,
                           M,
                           N,
                           lda,
                           fill_stride,
                           batch_count,
                           [index_stride, lda, K, k_is_row] __host__ __device__(size_t idx) -> T {
                               auto in_batch = idx % index_stride;
                               auto j        = in_batch / lda;
                               auto i        = in_batch - j * lda;
                               return integer_exact_sparse_k_kept(
                                          k_is_row ? i : j, K, k_is_row ? j : i)
                                          ? T(float(1 + pseudo_random_device(idx) % 2))
                                          : T(0);
                           });
            }
            else if(abc == ABC_dims::A || abc == ABC_dims::C)
            {
                fill_batch(A, M, N, lda, stride, batch_count, [] __host__ __device__ (size_t idx) -> T {
                    return small_int_positive<T>(idx);
                });
            }
            else if(abc == ABC_dims::B)
            {
                // Checkerboard ±: (i^j)&1 so first element of each row and column alternates
                // Use an effective stride that is never zero and at least large enough
                // to contain one full matrix, to avoid division by a potentially zero stride.
                // Offset PRNG index for B so {0,1,2} magnitudes differ from A (same idx would
                // correlate via pseudo_random_device).
                constexpr size_t kBSeedOffset = 1000003; // large prime
                size_t effective_stride = stride ? std::max(stride, lda * N) : lda * N;
                fill_batch(A, M, N, lda, effective_stride, batch_count, [effective_stride, lda] __host__ __device__ (size_t idx) -> T {
                    auto b        = idx / effective_stride;
                    auto in_batch = idx - b * effective_stride;
                    auto j        = in_batch / lda;
                    auto i        = in_batch - j * lda;
                    auto value    = small_int_positive<T>(idx + kBSeedOffset);
                    return (i ^ j) & 1 ? value : negate(value);
                });
            }
            break;
        }
        case hipblaslt_initialization::fp16_accumulator_probe:
            if constexpr(std::is_same_v<T, hipblasLtHalf>)
            {
                if(abc == ABC_dims::A)
                {
                    const float fmax = 65504.f - 4.f;
                    fill_batch(A, M, N, lda, stride, batch_count, [fmax] __host__ __device__ (size_t) -> T {
                        return T(hipblasLtHalf(fmax));
                    });
                }
                else if(abc == ABC_dims::B)
                {
                    // Match integer_exact B: use effective_stride in fill_batch so batch_count>1 with
                    // stride==0 still covers every batch slab (stride_b defaults to 0 in Arguments).
                    size_t effective_stride = stride ? std::max(stride, lda * N) : lda * N;
                    fill_batch(A, M, N, lda, effective_stride, batch_count, [effective_stride, lda] __host__ __device__ (size_t idx) -> T {
                        auto b        = idx / effective_stride;
                        auto in_batch = idx - b * effective_stride;
                        auto n        = in_batch / lda;
                        auto k        = in_batch - n * lda;
                        (void)n;
                        const float f2 = 2.f;
                        if((k % 2) == 0)
                            return T(hipblasLtHalf(f2));
                        return T(hipblasLtHalf(-f2));
                    });
                }
                else
                {
                    fill_batch(A, M, N, lda, stride, batch_count, [] __host__ __device__ (size_t) -> T { return T(0); });
                }
            }
            else
            {
                fill_batch(A, M, N, lda, stride, batch_count, [] __host__ __device__ (size_t) -> T { return T(0); });
            }
            break;
        case hipblaslt_initialization::inf:
            if constexpr(std::is_floating_point_v<T> || std::is_same_v<T, hipblasLtHalf>
                         || std::is_same_v<T, hip_bfloat16>)
            {
                fill_batch(A, M, N, lda, stride, batch_count, [](size_t idx) -> T {
                    return T(std::numeric_limits<float>::infinity());
                });
            }
            else
            {
                hipblaslt_cerr << "hipblaslt_init_device: inf initialization only supported for "
                                  "floating-point types"
                               << std::endl;
            }
            break;
        case hipblaslt_initialization::neg_zero:
            if constexpr(std::is_floating_point_v<T> || std::is_same_v<T, hipblasLtHalf>
                         || std::is_same_v<T, hip_bfloat16>)
            {
                fill_batch(A, M, N, lda, stride, batch_count, [](size_t idx) -> T {
                    return T(-0.0);
                });
            }
            else
            {
                hipblaslt_cerr << "hipblaslt_init_device: neg_zero initialization only supported for "
                                  "floating-point types"
                               << std::endl;
            }
            break;
        case hipblaslt_initialization::neg_inf:
            if constexpr(std::is_floating_point_v<T> || std::is_same_v<T, hipblasLtHalf>
                         || std::is_same_v<T, hip_bfloat16>)
            {
                fill_batch(A, M, N, lda, stride, batch_count, [](size_t idx) -> T {
                    return T(-std::numeric_limits<float>::infinity());
                });
            }
            else
            {
                hipblaslt_cerr << "hipblaslt_init_device: neg_inf initialization only supported for "
                                  "floating-point types"
                               << std::endl;
            }
            break;
        case hipblaslt_initialization::nan:
            if constexpr(std::is_floating_point_v<T> || std::is_same_v<T, hipblasLtHalf>
                         || std::is_same_v<T, hip_bfloat16>)
            {
                std::array<T, 100> rand_nans;
                for(auto& r : rand_nans)
                    r = T(hipblaslt_nan_rng());
                fill_batch(A, M, N, lda, stride, batch_count, [rand_nans](size_t idx) -> T {
                    return rand_nans[pseudo_random_device(idx) % rand_nans.size()];
                });
            }
            else
            {
                hipblaslt_cerr << "hipblaslt_init_device: nan initialization only supported for "
                                  "floating-point types"
                               << std::endl;
            }
            break;
        default:
            hipblaslt_cerr << "Error type in hipblaslt_init_device" << std::endl;
            break;
        }
    }
}

// Complex fp16/bf16 accumulator probe on interleaved components: A = 1+1i, C = 0 and B real,
// +c for the first half of K and -c for the second. The exact result is 0, but the running sum
// leaves fp16 range (CH) or bf16 precision (CBF) before it cancels, also when a kernel keeps its
// accumulator in reduced precision only between K chunks of up to 128 (K >= 1024).
template <typename T>
static void fill_complex_lowp_accumulator_probe(
    ABC_dims abc, T* A, size_t M, size_t N, size_t lda, size_t stride, size_t batch_count, float c)
{
    const size_t ld = 2 * lda; // component view: 2*M real components per column
    if(abc != ABC_dims::B)
    {
        const float v = abc == ABC_dims::A ? 1.f : 0.f;
        fill_batch(A, 2 * M, N, ld, 2 * stride, batch_count,
                   [v] __host__ __device__(size_t) -> T { return T(v); });
        return;
    }
    // Match fp16_accumulator_probe B: a nonzero stride spanning each slab. For B, M is K.
    const size_t eff = stride ? std::max(2 * stride, ld * N) : ld * N;
    auto value = [eff, ld, M, c] __host__ __device__(size_t idx) -> T {
        const size_t r = (idx % eff) % ld;
        if(r & 1)
            return T(0.f); // imaginary part of B
        return T(r / 2 < M / 2 ? c : -c);
    };
    fill_batch(A, 2 * M, N, ld, eff, batch_count, value);
}

void hipblaslt_init_device(ABC_dims                 abc,
                           hipblaslt_initialization init,
                           bool                     is_nan,
                           void*                    A,
                           size_t                   M,
                           size_t                   N,
                           size_t                   lda,
                           hipDataType              type,
                           size_t                   stride,
                           size_t                   batch_count,
                           int                      norm_dist_one_special_type,
                           size_t                   batch_index)
{
    if(init == hipblaslt_initialization::inf_neg_inf)
    {
        if(type != HIP_R_16F && type != HIP_R_16BF && type != HIP_R_32F && type != HIP_R_64F)
            throw std::invalid_argument("inf_neg_inf requires f16, bf16, f32, or f64 storage");
        init = abc == ABC_dims::B ? hipblaslt_initialization::neg_inf
                                  : hipblaslt_initialization::inf;
    }

    switch(type)
    {
    case HIP_R_32F:
        hipblaslt_init_device<float>(
            abc, init, is_nan, static_cast<float*>(A), M, N, lda, stride, batch_count, norm_dist_one_special_type, batch_index);
        break;
    case HIP_R_64F:
        hipblaslt_init_device<double>(
            abc, init, is_nan, static_cast<double*>(A), M, N, lda, stride, batch_count, norm_dist_one_special_type, batch_index);
        break;
    case HIP_R_16F:
        hipblaslt_init_device<hipblasLtHalf>(
            abc, init, is_nan, static_cast<hipblasLtHalf*>(A), M, N, lda, stride, batch_count, norm_dist_one_special_type, batch_index);
        break;
    case HIP_R_16BF:
        hipblaslt_init_device<hip_bfloat16>(
            abc, init, is_nan, static_cast<hip_bfloat16*>(A), M, N, lda, stride, batch_count, norm_dist_one_special_type, batch_index);
        break;
#if HIP_FP8_TYPE_FNUZ
    case HIP_R_8F_E4M3_FNUZ:
        hipblaslt_init_device<hipblaslt_f8_fnuz>(
            abc, init, is_nan, static_cast<hipblaslt_f8_fnuz*>(A), M, N, lda, stride, batch_count, norm_dist_one_special_type, batch_index);
        break;
    case HIP_R_8F_E5M2_FNUZ:
        hipblaslt_init_device<hipblaslt_bf8_fnuz>(
            abc, init, is_nan, static_cast<hipblaslt_bf8_fnuz*>(A), M, N, lda, stride, batch_count, norm_dist_one_special_type, batch_index);
        break;
#endif
#if HIP_FP8_TYPE_OCP
    case HIP_R_8F_E4M3:
        hipblaslt_init_device<hipblaslt_f8>(
            abc, init, is_nan, static_cast<hipblaslt_f8*>(A), M, N, lda, stride, batch_count, norm_dist_one_special_type, batch_index);
        break;
    case HIP_R_8F_E5M2:
        hipblaslt_init_device<hipblaslt_bf8>(
            abc, init, is_nan, static_cast<hipblaslt_bf8*>(A), M, N, lda, stride, batch_count, norm_dist_one_special_type, batch_index);
        break;
#endif
    case HIP_R_32I:
        hipblaslt_init_device<int32_t>(
            abc, init, is_nan, static_cast<int32_t*>(A), M, N, lda, stride, batch_count, norm_dist_one_special_type, batch_index);
        break;
    case HIP_R_8I:
        hipblaslt_init_device<hipblasLtInt8>(
            abc, init, is_nan, static_cast<hipblasLtInt8*>(A), M, N, lda, stride, batch_count, norm_dist_one_special_type, batch_index);
        break;
    case HIP_R_8F_UE8M0:
        hipblaslt_init_device<hipblaslt_e8>(
            abc, init, is_nan, static_cast<hipblaslt_e8*>(A), M, N, lda, stride, batch_count, norm_dist_one_special_type, batch_index);
        break;
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wswitch"
    case HIP_R_8F_E5M3_EXT:
#pragma GCC diagnostic pop
        hipblaslt_init_device<hipblaslt_e5m3>(
            abc, init, is_nan, static_cast<hipblaslt_e5m3*>(A), M, N, lda, stride, batch_count, norm_dist_one_special_type, batch_index);
        break;
#if defined(HIPBLASLT_USE_FP6)
    case static_cast<hipDataType>(HIP_R_6F_E2M3):
        hipblaslt_init_device<hipblaslt_f6x16>(
            abc, init, is_nan, static_cast<hipblaslt_f6x16*>(A), M, N, lda, stride, batch_count, norm_dist_one_special_type, batch_index);
        break;
#endif
#if defined(HIPBLASLT_USE_BF6)
    case static_cast<hipDataType>(HIP_R_6F_E3M2):
        hipblaslt_init_device<hipblaslt_bf6x16>(
            abc, init, is_nan, static_cast<hipblaslt_bf6x16*>(A), M, N, lda, stride, batch_count, norm_dist_one_special_type, batch_index);
        break;
#endif
#if defined(HIPBLASLT_USE_FP4)
    case static_cast<hipDataType>(HIP_R_4F_E2M1):
        hipblaslt_init_device<hipblaslt_f4x2>(
            abc, init, is_nan, static_cast<hipblaslt_f4x2*>(A), M, N, lda, stride, batch_count, norm_dist_one_special_type, batch_index);
        break;
#endif
    case HIP_C_32F:
        hipblaslt_init_device<std::complex<float>>(abc,
                                                   init,
                                                   is_nan,
                                                   static_cast<std::complex<float>*>(A),
                                                   M,
                                                   N,
                                                   lda,
                                                   stride,
                                                   batch_count);
        break;
    case HIP_C_64F:
        hipblaslt_init_device<std::complex<double>>(abc,
                                                    init,
                                                    is_nan,
                                                    static_cast<std::complex<double>*>(A),
                                                    M,
                                                    N,
                                                    lda,
                                                    stride,
                                                    batch_count);
        break;
    case HIP_C_16F:
    case HIP_C_16BF:
        if(init == hipblaslt_initialization::fp16_accumulator_probe)
        {
            if(type == HIP_C_16F) // 32 * 2048 already exceeds the fp16 range; K >= 1024 for both
                fill_complex_lowp_accumulator_probe(
                    abc, static_cast<hipblasLtHalf*>(A), M, N, lda, stride, batch_count, 2048.f);
            else // multiples of 1 + 2^-7 need more than bf16's 8 significant bits
                fill_complex_lowp_accumulator_probe(
                    abc, static_cast<hip_bfloat16*>(A), M, N, lda, stride, batch_count, 1.0078125f);
            break;
        }
        // Interleaved complex fp16/bf16: initialize as 2*M real components per column.
        hipblaslt_init_device(abc,
                              init,
                              is_nan,
                              A,
                              2 * M,
                              N,
                              2 * lda,
                              type == HIP_C_16F ? HIP_R_16F : HIP_R_16BF,
                              2 * stride,
                              batch_count,
                              norm_dist_one_special_type);
        break;
    default:
        hipblaslt_cerr << "Error type in hipblaslt_init_device" << std::endl;
        break;
    }
}
