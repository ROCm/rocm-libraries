// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

// Built without fast-math and without floating-point contraction: the
// summation order written here is the result contract (see kernels.hpp).

#include "kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <vector>

// __builtin_cpu_supports needs compiler-rt's CPU model, which MSVC-target links
// do not provide; Windows uses the scalar kernels.
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__)) && \
    !defined(_WIN32)
#define TILEWRIGHT_X86_DISPATCH 1
#include <immintrin.h>
#else
#define TILEWRIGHT_X86_DISPATCH 0
#endif

namespace tilewright {
namespace detail {
namespace {

float reduce16(const float* a) {
  float t8[8];
  for (int i = 0; i < 8; ++i) t8[i] = a[i] + a[i + 8];
  float t4[4];
  for (int i = 0; i < 4; ++i) t4[i] = t8[i] + t8[i + 4];
  return (t4[0] + t4[2]) + (t4[1] + t4[3]);
}

template <bool Relu>
float finish(float v) {
  return Relu ? (v > 0.0f ? v : 0.0f) : v;
}

template <bool Relu>
void linear_scalar(const float* W,
                   const float* b,
                   const float* x,
                   std::size_t m,
                   std::size_t k,
                   float* out) {
  const std::size_t kv = k & ~static_cast<std::size_t>(15);
  for (std::size_t i = 0; i < m; ++i) {
    const float* w = W + i * k;
    float acc[16]  = {};
    for (std::size_t j = 0; j < kv; j += 16)
      for (std::size_t l = 0; l < 16; ++l) acc[l] = std::fma(w[j + l], x[j + l], acc[l]);
    float v = b[i] + reduce16(acc);
    for (std::size_t j = kv; j < k; ++j) v = v + w[j] * x[j];
    out[i] = finish<Relu>(v);
  }
}

float block_at(const BlockWeights& W, std::size_t e) {
  switch (W.type) {
    case BlockWeights::Type::F32: return static_cast<const float*>(W.data)[e];
    case BlockWeights::Type::Bf16: {
      const std::uint32_t bits =
          static_cast<std::uint32_t>(static_cast<const std::uint16_t*>(W.data)[e]) << 16;
      float v;
      std::memcpy(&v, &bits, sizeof v);
      return v;
    }
    case BlockWeights::Type::Int8:
      return W.scale * static_cast<float>(static_cast<const std::int8_t*>(W.data)[e]);
  }
  return 0.0f;
}

// One row at a time through an fp32 kernel, whose rows do not depend on how
// many it is given.
template <
    void (*Linear)(const float*, const float*, const float*, std::size_t, std::size_t, float*),
    float (*Dot)(const float*, const float*, std::size_t)>
void linear_block_rows(const BlockWeights& W,
                       const float* b,
                       const float* x,
                       std::size_t m,
                       std::size_t k,
                       float* out) {
  thread_local std::vector<float> row;
  row.resize(k);
  for (std::size_t i = 0; i < m; ++i) {
    const std::size_t base = (i / 16) * k * 16 + i % 16;
    for (std::size_t j = 0; j < k; ++j) row[j] = block_at(W, base + j * 16);
    if (b == nullptr)
      out[i] = Dot(row.data(), x, k);
    else
      Linear(row.data(), b + i, x, 1, k, out + i);
  }
}

float dot_scalar(const float* a, const float* b, std::size_t n) {
  const std::size_t nv = n & ~static_cast<std::size_t>(15);
  float acc[16]        = {};
  for (std::size_t j = 0; j < nv; j += 16)
    for (std::size_t l = 0; l < 16; ++l) acc[l] = std::fma(a[j + l], b[j + l], acc[l]);
  float s = reduce16(acc);
  for (std::size_t j = nv; j < n; ++j) s = s + a[j] * b[j];
  return s;
}

void interaction_batch_scalar(const float* W,
                              const float* b,
                              const float* w2,
                              const float* X,
                              std::size_t m,
                              std::size_t k,
                              std::size_t nc,
                              float* hidden,
                              float* out) {
  const std::size_t kv = k & ~static_cast<std::size_t>(15);
  const std::size_t mv = m & ~static_cast<std::size_t>(15);
  for (std::size_t c = 0; c < nc; ++c) {
    for (std::size_t i = 0; i < m; ++i) {
      const float* w = W + i * k;
      float acc[16]  = {};
      for (std::size_t j = 0; j < kv; j += 16)
        for (std::size_t l = 0; l < 16; ++l)
          acc[l] = std::fma(w[j + l], X[(j + l) * kBatch + c], acc[l]);
      float v = b[i] + reduce16(acc);
      for (std::size_t j = kv; j < k; ++j) v = v + w[j] * X[j * kBatch + c];
      hidden[i * kBatch + c] = finish<true>(v);
    }
    float acc[16] = {};
    for (std::size_t i = 0; i < mv; i += 16)
      for (std::size_t l = 0; l < 16; ++l)
        acc[l] = std::fma(w2[i + l], hidden[(i + l) * kBatch + c], acc[l]);
    float s = reduce16(acc);
    for (std::size_t i = mv; i < m; ++i) s = s + w2[i] * hidden[i * kBatch + c];
    out[c] = s;
  }
}

void whiten_batch_scalar(float* X,
                         const float* mean,
                         const float* scale,
                         const float* lo,
                         const float* hi,
                         std::size_t k) {
  for (std::size_t j = 0; j < k; ++j) {
    float* row = X + j * kBatch;
    for (std::size_t c = 0; c < kBatch; ++c) {
      const float v = lo != nullptr ? std::min(std::max(row[c], lo[j]), hi[j]) : row[c];
      row[c]        = (v - mean[j]) / scale[j];
    }
  }
}

bool finite_bits(float v) {
  std::uint32_t bits;
  std::memcpy(&bits, &v, sizeof bits);
  return (bits & 0x7F800000u) != 0x7F800000u;
}

float finite_or_lowest(float v) { return finite_bits(v) ? v : -std::numeric_limits<float>::infinity(); }

// The rows of one block through linear_block_rows' row dot product.
template <float (*Dot)(const float*, const float*, std::size_t)>
void block_terms_rows(const float* W,
                      const float* x,
                      std::size_t m,
                      std::size_t k,
                      float divisor,
                      float* out) {
  thread_local std::vector<float> row;
  row.resize(k);
  for (std::size_t i = 0; i < m; ++i) {
    for (std::size_t j = 0; j < k; ++j) row[j] = W[j * 16 + i];
    out[i] = finite_or_lowest(Dot(row.data(), x, k) / divisor);
  }
}

void block_terms8_scalar(const std::int8_t* W,
                         const float* scale,
                         const float* x,
                         std::size_t m,
                         std::size_t k,
                         float divisor,
                         float* out) {
  thread_local std::vector<float> row;
  row.resize(k);
  for (std::size_t i = 0; i < m; ++i) {
    for (std::size_t j = 0; j < k; ++j) row[j] = static_cast<float>(W[j * 16 + i]);
    out[i] = finite_or_lowest(dot_scalar(row.data(), x, k) * scale[i] / divisor);
  }
}

void first_pass_values_scalar(const float* e,
                              const double* sums,
                              double factor,
                              std::size_t n,
                              std::uint32_t* value) {
  for (std::size_t i = 0; i < n; ++i)
    value[i] = order_value(finite_bits(e[i])
                               ? static_cast<float>(static_cast<double>(e[i]) + factor * sums[i])
                               : e[i]);
}

void group_most_scalar(const std::uint32_t* value,
                       std::size_t n,
                       std::size_t groups,
                       std::uint32_t* most) {
  std::fill(most, most + groups, 0u);
  for (std::size_t i = 0, g = 0; i < n; ++i) {
    most[g] = std::max(most[g], value[i]);
    g       = g + 1 == groups ? 0 : g + 1;
  }
}

std::size_t keys_at_least_scalar(const std::uint32_t* value,
                                 const std::size_t* index,
                                 std::size_t n,
                                 std::uint32_t threshold,
                                 std::uint64_t* out) {
  std::size_t count = 0;
  for (std::size_t i = 0; i < n; ++i) {
    out[count] = (std::uint64_t{value[i]} << 32) |
                 (0xFFFFFFFFull - static_cast<std::uint32_t>(index[i]));
    count += value[i] >= threshold ? 1 : 0;
  }
  return count;
}

double finite_sum_scalar(const float* v, std::size_t n, std::size_t* count) {
  double sum    = 0.0;
  std::size_t c = 0;
  for (std::size_t i = 0; i < n; ++i)
    if (finite_bits(v[i])) {
      sum += v[i];
      ++c;
    }
  *count = c;
  return sum;
}

const Kernels kScalar = {Isa::Scalar,
                         &linear_scalar<false>,
                         &linear_scalar<true>,
                         &linear_block_rows<&linear_scalar<false>, &dot_scalar>,
                         &linear_block_rows<&linear_scalar<true>, &dot_scalar>,
                         &dot_scalar,
                         &interaction_batch_scalar,
                         &whiten_batch_scalar,
                         &block_terms_rows<&dot_scalar>,
                         &block_terms8_scalar,
                         &first_pass_values_scalar,
                         &group_most_scalar,
                         &keys_at_least_scalar,
                         &finite_sum_scalar};

#if TILEWRIGHT_X86_DISPATCH

#define TILEWRIGHT_AVX2 __attribute__((target("avx2,fma")))
#define TILEWRIGHT_AVX512 __attribute__((target("avx512f")))

// Lanes 0-7 in `lo`, 8-15 in `hi`.
TILEWRIGHT_AVX2 inline float reduce_avx2(__m256 lo, __m256 hi) {
  const __m256 s8 = _mm256_add_ps(lo, hi);
  const __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(s8), _mm256_extractf128_ps(s8, 1));
  const __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
  return _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 0x55)));
}

TILEWRIGHT_AVX512 inline float reduce_avx512(__m512 v) {
  const __m256 lo = _mm512_castps512_ps256(v);
  const __m256 hi = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(v), 1));
  const __m256 s8 = _mm256_add_ps(lo, hi);
  const __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(s8), _mm256_extractf128_ps(s8, 1));
  const __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
  return _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 0x55)));
}

// Rows are processed four at a time for instruction-level parallelism; each
// row's arithmetic is the same as in the one-row loop.
template <bool Relu>
TILEWRIGHT_AVX2 void linear_avx2(const float* W,
                                 const float* b,
                                 const float* x,
                                 std::size_t m,
                                 std::size_t k,
                                 float* out) {
  const std::size_t kv = k & ~static_cast<std::size_t>(15);
  std::size_t i        = 0;
  for (; i + 4 <= m; i += 4) {
    const float* w0 = W + i * k;
    const float* w1 = w0 + k;
    const float* w2 = w1 + k;
    const float* w3 = w2 + k;
    __m256 l0 = _mm256_setzero_ps(), h0 = l0, l1 = l0, h1 = l0, l2 = l0, h2 = l0, l3 = l0, h3 = l0;
    for (std::size_t j = 0; j < kv; j += 16) {
      const __m256 xl = _mm256_loadu_ps(x + j);
      const __m256 xh = _mm256_loadu_ps(x + j + 8);
      l0              = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + j), xl, l0);
      h0              = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + j + 8), xh, h0);
      l1              = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + j), xl, l1);
      h1              = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + j + 8), xh, h1);
      l2              = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + j), xl, l2);
      h2              = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + j + 8), xh, h2);
      l3              = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + j), xl, l3);
      h3              = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + j + 8), xh, h3);
    }
    float v0 = b[i] + reduce_avx2(l0, h0);
    float v1 = b[i + 1] + reduce_avx2(l1, h1);
    float v2 = b[i + 2] + reduce_avx2(l2, h2);
    float v3 = b[i + 3] + reduce_avx2(l3, h3);
    for (std::size_t j = kv; j < k; ++j) {
      const float xj = x[j];
      v0             = v0 + w0[j] * xj;
      v1             = v1 + w1[j] * xj;
      v2             = v2 + w2[j] * xj;
      v3             = v3 + w3[j] * xj;
    }
    out[i]     = finish<Relu>(v0);
    out[i + 1] = finish<Relu>(v1);
    out[i + 2] = finish<Relu>(v2);
    out[i + 3] = finish<Relu>(v3);
  }
  for (; i < m; ++i) {
    const float* w = W + i * k;
    __m256 lo = _mm256_setzero_ps(), hi = lo;
    for (std::size_t j = 0; j < kv; j += 16) {
      lo = _mm256_fmadd_ps(_mm256_loadu_ps(w + j), _mm256_loadu_ps(x + j), lo);
      hi = _mm256_fmadd_ps(_mm256_loadu_ps(w + j + 8), _mm256_loadu_ps(x + j + 8), hi);
    }
    float v = b[i] + reduce_avx2(lo, hi);
    for (std::size_t j = kv; j < k; ++j) v = v + w[j] * x[j];
    out[i] = finish<Relu>(v);
  }
}

TILEWRIGHT_AVX2 float dot_avx2(const float* a, const float* b, std::size_t n) {
  const std::size_t nv = n & ~static_cast<std::size_t>(15);
  __m256 lo = _mm256_setzero_ps(), hi = lo;
  for (std::size_t j = 0; j < nv; j += 16) {
    lo = _mm256_fmadd_ps(_mm256_loadu_ps(a + j), _mm256_loadu_ps(b + j), lo);
    hi = _mm256_fmadd_ps(_mm256_loadu_ps(a + j + 8), _mm256_loadu_ps(b + j + 8), hi);
  }
  float s = reduce_avx2(lo, hi);
  for (std::size_t j = nv; j < n; ++j) s = s + a[j] * b[j];
  return s;
}

// Rows are processed eight, then four at a time for instruction-level
// parallelism; each row's arithmetic is the same as in the one-row loop.
template <bool Relu>
TILEWRIGHT_AVX512 void linear_avx512(const float* W,
                                     const float* b,
                                     const float* x,
                                     std::size_t m,
                                     std::size_t k,
                                     float* out) {
  const std::size_t kv = k & ~static_cast<std::size_t>(15);
  std::size_t i        = 0;
  for (; i + 8 <= m; i += 8) {
    const float* w = W + i * k;
    __m512 a[8];
    for (int r = 0; r < 8; ++r) a[r] = _mm512_setzero_ps();
    for (std::size_t j = 0; j < kv; j += 16) {
      const __m512 xv = _mm512_loadu_ps(x + j);
      for (int r = 0; r < 8; ++r) a[r] = _mm512_fmadd_ps(_mm512_loadu_ps(w + r * k + j), xv, a[r]);
    }
    float v[8];
    for (int r = 0; r < 8; ++r) v[r] = b[i + r] + reduce_avx512(a[r]);
    for (std::size_t j = kv; j < k; ++j) {
      const float xj = x[j];
      for (int r = 0; r < 8; ++r) v[r] = v[r] + w[r * k + j] * xj;
    }
    for (int r = 0; r < 8; ++r) out[i + r] = finish<Relu>(v[r]);
  }
  for (; i + 4 <= m; i += 4) {
    const float* w0 = W + i * k;
    const float* w1 = w0 + k;
    const float* w2 = w1 + k;
    const float* w3 = w2 + k;
    __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    for (std::size_t j = 0; j < kv; j += 16) {
      const __m512 xv = _mm512_loadu_ps(x + j);
      a0              = _mm512_fmadd_ps(_mm512_loadu_ps(w0 + j), xv, a0);
      a1              = _mm512_fmadd_ps(_mm512_loadu_ps(w1 + j), xv, a1);
      a2              = _mm512_fmadd_ps(_mm512_loadu_ps(w2 + j), xv, a2);
      a3              = _mm512_fmadd_ps(_mm512_loadu_ps(w3 + j), xv, a3);
    }
    float v0 = b[i] + reduce_avx512(a0);
    float v1 = b[i + 1] + reduce_avx512(a1);
    float v2 = b[i + 2] + reduce_avx512(a2);
    float v3 = b[i + 3] + reduce_avx512(a3);
    for (std::size_t j = kv; j < k; ++j) {
      const float xj = x[j];
      v0             = v0 + w0[j] * xj;
      v1             = v1 + w1[j] * xj;
      v2             = v2 + w2[j] * xj;
      v3             = v3 + w3[j] * xj;
    }
    out[i]     = finish<Relu>(v0);
    out[i + 1] = finish<Relu>(v1);
    out[i + 2] = finish<Relu>(v2);
    out[i + 3] = finish<Relu>(v3);
  }
  for (; i < m; ++i) {
    const float* w = W + i * k;
    __m512 acc     = _mm512_setzero_ps();
    for (std::size_t j = 0; j < kv; j += 16)
      acc = _mm512_fmadd_ps(_mm512_loadu_ps(w + j), _mm512_loadu_ps(x + j), acc);
    float v = b[i] + reduce_avx512(acc);
    for (std::size_t j = kv; j < k; ++j) v = v + w[j] * x[j];
    out[i] = finish<Relu>(v);
  }
}

// Entries e .. e + 15 of a BlockWeights matrix: one column of a block.
struct F32Blocks {
  const float* p;
  TILEWRIGHT_AVX512 __m512 v(std::size_t e) const { return _mm512_loadu_ps(p + e); }
};

struct Bf16Blocks {
  const std::uint16_t* p;
  TILEWRIGHT_AVX512 __m512 v(std::size_t e) const {
    const __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + e));
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16));
  }
};

struct Int8Blocks {
  const std::int8_t* p;
  float scale;
  TILEWRIGHT_AVX512 __m512 v(std::size_t e) const {
    const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + e));
    return _mm512_mul_ps(_mm512_set1_ps(scale), _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q)));
  }
};

// One block of 16 rows per vector, lane r holding row r: accumulator l takes
// the columns j = l mod 16 in order, the accumulators are summed in the
// reduce16 order, then the bias (if any) and the remaining columns are
// added, so each lane has the arithmetic of its row in the row kernels.
template <bool Relu, class Blocks>
TILEWRIGHT_AVX512 void linear_blocks_avx512_t(const Blocks& w,
                                              const float* b,
                                              const float* x,
                                              std::size_t m,
                                              std::size_t k,
                                              float* out) {
  const std::size_t kv = k & ~static_cast<std::size_t>(15);
  for (std::size_t i = 0; i < m; i += 16) {
    const std::size_t rows = m - i < 16 ? m - i : 16;
    const __mmask16 mask   = static_cast<__mmask16>((1u << rows) - 1u);
    const std::size_t base = i * k;
    __m512 a[16];
    for (int l = 0; l < 16; ++l) a[l] = _mm512_setzero_ps();
    for (std::size_t j = 0; j < kv; j += 16)
      for (int l = 0; l < 16; ++l)
        a[l] = _mm512_fmadd_ps(w.v(base + (j + l) * 16), _mm512_set1_ps(x[j + l]), a[l]);
    for (int l = 0; l < 8; ++l) a[l] = _mm512_add_ps(a[l], a[l + 8]);
    for (int l = 0; l < 4; ++l) a[l] = _mm512_add_ps(a[l], a[l + 4]);
    __m512 v = _mm512_add_ps(_mm512_add_ps(a[0], a[2]), _mm512_add_ps(a[1], a[3]));
    if (b != nullptr) v = _mm512_add_ps(_mm512_maskz_loadu_ps(mask, b + i), v);
    for (std::size_t j = kv; j < k; ++j)
      v = _mm512_add_ps(v, _mm512_mul_ps(w.v(base + j * 16), _mm512_set1_ps(x[j])));
    // max(v, 0) is 0 for NaN and -0, as finish<true> is.
    if (Relu) v = _mm512_max_ps(v, _mm512_setzero_ps());
    _mm512_mask_storeu_ps(out + i, mask, v);
  }
}

template <bool Relu>
TILEWRIGHT_AVX512 void linear_blocks_avx512(const BlockWeights& W,
                                            const float* b,
                                            const float* x,
                                            std::size_t m,
                                            std::size_t k,
                                            float* out) {
  switch (W.type) {
    case BlockWeights::Type::F32:
      return linear_blocks_avx512_t<Relu>(
          F32Blocks{static_cast<const float*>(W.data)}, b, x, m, k, out);
    case BlockWeights::Type::Bf16:
      return linear_blocks_avx512_t<Relu>(
          Bf16Blocks{static_cast<const std::uint16_t*>(W.data)}, b, x, m, k, out);
    case BlockWeights::Type::Int8:
      return linear_blocks_avx512_t<Relu>(
          Int8Blocks{static_cast<const std::int8_t*>(W.data), W.scale}, b, x, m, k, out);
  }
}

TILEWRIGHT_AVX512 float dot_avx512(const float* a, const float* b, std::size_t n) {
  const std::size_t nv = n & ~static_cast<std::size_t>(15);
  __m512 acc           = _mm512_setzero_ps();
  for (std::size_t j = 0; j < nv; j += 16)
    acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + j), _mm512_loadu_ps(b + j), acc);
  float s = reduce_avx512(acc);
  for (std::size_t j = nv; j < n; ++j) s = s + a[j] * b[j];
  return s;
}

// One column per vector lane: lane c of a row holds the row arithmetic of
// column c. Accumulators l and l + 8 are formed as a pair and summed at once,
// the first step of the reduce16 order.
TILEWRIGHT_AVX2 inline __m256 lane_dot_avx2(const float* w,
                                            const float* rows,
                                            std::size_t n,
                                            const float* bias) {
  const std::size_t nv = n & ~static_cast<std::size_t>(15);
  __m256 t8[8];
  for (std::size_t l = 0; l < 8; ++l) {
    __m256 lo = _mm256_setzero_ps(), hi = lo;
    for (std::size_t j = 0; j < nv; j += 16) {
      lo = _mm256_fmadd_ps(_mm256_set1_ps(w[j + l]), _mm256_loadu_ps(rows + (j + l) * kBatch), lo);
      hi = _mm256_fmadd_ps(
          _mm256_set1_ps(w[j + l + 8]), _mm256_loadu_ps(rows + (j + l + 8) * kBatch), hi);
    }
    t8[l] = _mm256_add_ps(lo, hi);
  }
  __m256 t4[4];
  for (std::size_t l = 0; l < 4; ++l) t4[l] = _mm256_add_ps(t8[l], t8[l + 4]);
  __m256 v = _mm256_add_ps(_mm256_add_ps(t4[0], t4[2]), _mm256_add_ps(t4[1], t4[3]));
  if (bias != nullptr) v = _mm256_add_ps(_mm256_set1_ps(*bias), v);
  for (std::size_t j = nv; j < n; ++j)
    v = _mm256_add_ps(v, _mm256_mul_ps(_mm256_set1_ps(w[j]), _mm256_loadu_ps(rows + j * kBatch)));
  return v;
}

// std::max(v, lo) is lo > v ? lo : v, and std::min(v, hi) is hi < v ? hi : v,
// which _mm*_max_ps(lo, v) and _mm*_min_ps(hi, v) return.
TILEWRIGHT_AVX2 void whiten_batch_avx2(float* X,
                                       const float* mean,
                                       const float* scale,
                                       const float* lo,
                                       const float* hi,
                                       std::size_t k) {
  for (std::size_t j = 0; j < k; ++j) {
    float* row      = X + j * kBatch;
    const __m256 mu = _mm256_set1_ps(mean[j]), sd = _mm256_set1_ps(scale[j]);
    for (std::size_t c = 0; c < kBatch; c += 8) {
      __m256 v = _mm256_loadu_ps(row + c);
      if (lo != nullptr)
        v = _mm256_min_ps(_mm256_set1_ps(hi[j]), _mm256_max_ps(_mm256_set1_ps(lo[j]), v));
      _mm256_storeu_ps(row + c, _mm256_div_ps(_mm256_sub_ps(v, mu), sd));
    }
  }
}

TILEWRIGHT_AVX2 void interaction_batch_avx2(const float* W,
                                            const float* b,
                                            const float* w2,
                                            const float* X,
                                            std::size_t m,
                                            std::size_t k,
                                            std::size_t nc,
                                            float* hidden,
                                            float* out) {
  for (std::size_t c0 = 0; c0 < nc; c0 += 8) {
    // Without interaction inputs (k == 0) X is empty and may be null.
    const float* cols = k != 0 ? X + c0 : X;
    for (std::size_t i = 0; i < m; ++i)
      _mm256_storeu_ps(
          hidden + i * kBatch + c0,
          _mm256_max_ps(lane_dot_avx2(W + i * k, cols, k, b + i), _mm256_setzero_ps()));
    float s[8];
    _mm256_storeu_ps(s, lane_dot_avx2(w2, hidden + c0, m, nullptr));
    for (std::size_t c = c0; c < nc && c < c0 + 8; ++c) out[c] = s[c - c0];
  }
}

TILEWRIGHT_AVX512 inline __m512 lane_dot_avx512(const float* w,
                                                const float* rows,
                                                std::size_t n,
                                                const float* bias) {
  const std::size_t nv = n & ~static_cast<std::size_t>(15);
  __m512 t8[8];
  for (std::size_t l = 0; l < 8; ++l) {
    __m512 lo = _mm512_setzero_ps(), hi = lo;
    for (std::size_t j = 0; j < nv; j += 16) {
      lo = _mm512_fmadd_ps(_mm512_set1_ps(w[j + l]), _mm512_loadu_ps(rows + (j + l) * kBatch), lo);
      hi = _mm512_fmadd_ps(
          _mm512_set1_ps(w[j + l + 8]), _mm512_loadu_ps(rows + (j + l + 8) * kBatch), hi);
    }
    t8[l] = _mm512_add_ps(lo, hi);
  }
  __m512 t4[4];
  for (std::size_t l = 0; l < 4; ++l) t4[l] = _mm512_add_ps(t8[l], t8[l + 4]);
  __m512 v = _mm512_add_ps(_mm512_add_ps(t4[0], t4[2]), _mm512_add_ps(t4[1], t4[3]));
  if (bias != nullptr) v = _mm512_add_ps(_mm512_set1_ps(*bias), v);
  for (std::size_t j = nv; j < n; ++j)
    v = _mm512_add_ps(v, _mm512_mul_ps(_mm512_set1_ps(w[j]), _mm512_loadu_ps(rows + j * kBatch)));
  return v;
}

// lane_dot_avx512 of rows w0 and w1 with shared loads of `rows`: the
// accumulators of lanes l, l + 8, l + 4 and l + 12 are formed together and
// reduced to t4[l] at once.
TILEWRIGHT_AVX512 inline void lane_dot2_avx512(const float* w0,
                                               const float* w1,
                                               const float* rows,
                                               std::size_t n,
                                               float b0,
                                               float b1,
                                               __m512* v0,
                                               __m512* v1) {
  const std::size_t nv = n & ~static_cast<std::size_t>(15);
  __m512 s0[4], s1[4];
  for (std::size_t l = 0; l < 4; ++l) {
    __m512 a0 = _mm512_setzero_ps(), a8 = a0, a4 = a0, a12 = a0;
    __m512 c0 = a0, c8 = a0, c4 = a0, c12 = a0;
    for (std::size_t j = 0; j < nv; j += 16) {
      const __m512 x0  = _mm512_loadu_ps(rows + (j + l) * kBatch);
      const __m512 x8  = _mm512_loadu_ps(rows + (j + l + 8) * kBatch);
      const __m512 x4  = _mm512_loadu_ps(rows + (j + l + 4) * kBatch);
      const __m512 x12 = _mm512_loadu_ps(rows + (j + l + 12) * kBatch);
      a0               = _mm512_fmadd_ps(_mm512_set1_ps(w0[j + l]), x0, a0);
      a8               = _mm512_fmadd_ps(_mm512_set1_ps(w0[j + l + 8]), x8, a8);
      a4               = _mm512_fmadd_ps(_mm512_set1_ps(w0[j + l + 4]), x4, a4);
      a12              = _mm512_fmadd_ps(_mm512_set1_ps(w0[j + l + 12]), x12, a12);
      c0               = _mm512_fmadd_ps(_mm512_set1_ps(w1[j + l]), x0, c0);
      c8               = _mm512_fmadd_ps(_mm512_set1_ps(w1[j + l + 8]), x8, c8);
      c4               = _mm512_fmadd_ps(_mm512_set1_ps(w1[j + l + 4]), x4, c4);
      c12              = _mm512_fmadd_ps(_mm512_set1_ps(w1[j + l + 12]), x12, c12);
    }
    s0[l] = _mm512_add_ps(_mm512_add_ps(a0, a8), _mm512_add_ps(a4, a12));
    s1[l] = _mm512_add_ps(_mm512_add_ps(c0, c8), _mm512_add_ps(c4, c12));
  }
  __m512 r0 = _mm512_add_ps(_mm512_add_ps(s0[0], s0[2]), _mm512_add_ps(s0[1], s0[3]));
  __m512 r1 = _mm512_add_ps(_mm512_add_ps(s1[0], s1[2]), _mm512_add_ps(s1[1], s1[3]));
  r0        = _mm512_add_ps(_mm512_set1_ps(b0), r0);
  r1        = _mm512_add_ps(_mm512_set1_ps(b1), r1);
  for (std::size_t j = nv; j < n; ++j) {
    const __m512 x = _mm512_loadu_ps(rows + j * kBatch);
    r0             = _mm512_add_ps(r0, _mm512_mul_ps(_mm512_set1_ps(w0[j]), x));
    r1             = _mm512_add_ps(r1, _mm512_mul_ps(_mm512_set1_ps(w1[j]), x));
  }
  *v0 = r0;
  *v1 = r1;
}

TILEWRIGHT_AVX512 void whiten_batch_avx512(float* X,
                                           const float* mean,
                                           const float* scale,
                                           const float* lo,
                                           const float* hi,
                                           std::size_t k) {
  for (std::size_t j = 0; j < k; ++j) {
    float* row = X + j * kBatch;
    __m512 v   = _mm512_loadu_ps(row);
    if (lo != nullptr)
      v = _mm512_min_ps(_mm512_set1_ps(hi[j]), _mm512_max_ps(_mm512_set1_ps(lo[j]), v));
    _mm512_storeu_ps(
        row, _mm512_div_ps(_mm512_sub_ps(v, _mm512_set1_ps(mean[j])), _mm512_set1_ps(scale[j])));
  }
}

// lane_dot2_avx512 of R rows, w + r * k for r < R, with the bias b[r] and
// shared loads of `rows`; the remaining columns are added to the rows side by
// side.
template <int R>
TILEWRIGHT_AVX512 inline void lane_dotn_avx512(const float* w,
                                               std::size_t k,
                                               const float* rows,
                                               const float* b,
                                               __m512* v) {
  const std::size_t nv = k & ~static_cast<std::size_t>(15);
  __m512 s[R][4];
  for (std::size_t l = 0; l < 4; ++l) {
    __m512 half[R];
    for (std::size_t p = 0; p < 2; ++p) {
      __m512 a0[R], a1[R];
      for (int r = 0; r < R; ++r) a0[r] = a1[r] = _mm512_setzero_ps();
      for (std::size_t j = 0; j < nv; j += 16) {
        const std::size_t c0 = j + l + 4 * p, c1 = c0 + 8;
        const __m512 x0 = _mm512_loadu_ps(rows + c0 * kBatch);
        const __m512 x1 = _mm512_loadu_ps(rows + c1 * kBatch);
        for (int r = 0; r < R; ++r) {
          a0[r] = _mm512_fmadd_ps(_mm512_set1_ps(w[r * k + c0]), x0, a0[r]);
          a1[r] = _mm512_fmadd_ps(_mm512_set1_ps(w[r * k + c1]), x1, a1[r]);
        }
      }
      for (int r = 0; r < R; ++r) {
        const __m512 t = _mm512_add_ps(a0[r], a1[r]);
        if (p == 0)
          half[r] = t;
        else
          s[r][l] = _mm512_add_ps(half[r], t);
      }
    }
  }
  for (int r = 0; r < R; ++r) {
    const __m512 t =
        _mm512_add_ps(_mm512_add_ps(s[r][0], s[r][2]), _mm512_add_ps(s[r][1], s[r][3]));
    v[r] = _mm512_add_ps(_mm512_set1_ps(b[r]), t);
  }
  for (std::size_t j = nv; j < k; ++j) {
    const __m512 x = _mm512_loadu_ps(rows + j * kBatch);
    for (int r = 0; r < R; ++r)
      v[r] = _mm512_add_ps(v[r], _mm512_mul_ps(_mm512_set1_ps(w[r * k + j]), x));
  }
}

TILEWRIGHT_AVX512 void interaction_batch_avx512(const float* W,
                                                const float* b,
                                                const float* w2,
                                                const float* X,
                                                std::size_t m,
                                                std::size_t k,
                                                std::size_t nc,
                                                float* hidden,
                                                float* out) {
  constexpr int kRows = 8;
  std::size_t i       = 0;
  for (; i + kRows <= m; i += kRows) {
    __m512 v[kRows];
    lane_dotn_avx512<kRows>(W + i * k, k, X, b + i, v);
    for (int r = 0; r < kRows; ++r)
      _mm512_storeu_ps(hidden + (i + r) * kBatch, _mm512_max_ps(v[r], _mm512_setzero_ps()));
  }
  for (; i + 2 <= m; i += 2) {
    __m512 v0, v1;
    lane_dot2_avx512(W + i * k, W + (i + 1) * k, X, k, b[i], b[i + 1], &v0, &v1);
    _mm512_storeu_ps(hidden + i * kBatch, _mm512_max_ps(v0, _mm512_setzero_ps()));
    _mm512_storeu_ps(hidden + (i + 1) * kBatch, _mm512_max_ps(v1, _mm512_setzero_ps()));
  }
  for (; i < m; ++i)
    _mm512_storeu_ps(hidden + i * kBatch,
                     _mm512_max_ps(lane_dot_avx512(W + i * k, X, k, b + i), _mm512_setzero_ps()));
  float s[16];
  _mm512_storeu_ps(s, lane_dot_avx512(w2, hidden, m, nullptr));
  for (std::size_t c = 0; c < nc; ++c) out[c] = s[c];
}

// linear_blocks_avx512_t of one fp32 block without a bias, then the division
// and the non-finite lanes in the vector.
TILEWRIGHT_AVX512 void block_terms_avx512(const float* W,
                                          const float* x,
                                          std::size_t m,
                                          std::size_t k,
                                          float divisor,
                                          float* out) {
  const std::size_t kv = k & ~static_cast<std::size_t>(15);
  const __mmask16 mask = static_cast<__mmask16>((1u << m) - 1u);
  __m512 a[16];
  for (int l = 0; l < 16; ++l) a[l] = _mm512_setzero_ps();
  for (std::size_t j = 0; j < kv; j += 16)
    for (int l = 0; l < 16; ++l)
      a[l] = _mm512_fmadd_ps(_mm512_loadu_ps(W + (j + l) * 16), _mm512_set1_ps(x[j + l]), a[l]);
  for (int l = 0; l < 8; ++l) a[l] = _mm512_add_ps(a[l], a[l + 8]);
  for (int l = 0; l < 4; ++l) a[l] = _mm512_add_ps(a[l], a[l + 4]);
  __m512 v = _mm512_add_ps(_mm512_add_ps(a[0], a[2]), _mm512_add_ps(a[1], a[3]));
  for (std::size_t j = kv; j < k; ++j)
    v = _mm512_add_ps(v, _mm512_mul_ps(_mm512_loadu_ps(W + j * 16), _mm512_set1_ps(x[j])));
  v = _mm512_div_ps(v, _mm512_set1_ps(divisor));
  const __m512i exponent = _mm512_set1_epi32(0x7F800000);
  const __mmask16 finite =
      _mm512_cmpneq_epi32_mask(_mm512_and_si512(_mm512_castps_si512(v), exponent), exponent);
  v = _mm512_mask_blend_ps(finite, _mm512_set1_ps(-std::numeric_limits<float>::infinity()), v);
  // A whole block is stored unmasked, so that loads of it can take the data
  // from the store.
  if (m == 16)
    _mm512_storeu_ps(out, v);
  else
    _mm512_mask_storeu_ps(out, mask, v);
}

// Column j of an int8 block as fp32, exactly.
TILEWRIGHT_AVX512 inline __m512 int8_column_avx512(const std::int8_t* W, std::size_t j) {
  return _mm512_cvtepi32_ps(
      _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(W + j * 16))));
}

// block_terms_avx512 of one int8 block, then the rows' scales.
TILEWRIGHT_AVX512 void block_terms8_avx512(const std::int8_t* W,
                                           const float* scale,
                                           const float* x,
                                           std::size_t m,
                                           std::size_t k,
                                           float divisor,
                                           float* out) {
  const std::size_t kv = k & ~static_cast<std::size_t>(15);
  const __mmask16 mask = static_cast<__mmask16>((1u << m) - 1u);
  __m512 a[16];
  for (int l = 0; l < 16; ++l) a[l] = _mm512_setzero_ps();
  for (std::size_t j = 0; j < kv; j += 16)
    for (int l = 0; l < 16; ++l)
      a[l] = _mm512_fmadd_ps(int8_column_avx512(W, j + l), _mm512_set1_ps(x[j + l]), a[l]);
  for (int l = 0; l < 8; ++l) a[l] = _mm512_add_ps(a[l], a[l + 8]);
  for (int l = 0; l < 4; ++l) a[l] = _mm512_add_ps(a[l], a[l + 4]);
  __m512 v = _mm512_add_ps(_mm512_add_ps(a[0], a[2]), _mm512_add_ps(a[1], a[3]));
  for (std::size_t j = kv; j < k; ++j)
    v = _mm512_add_ps(v, _mm512_mul_ps(int8_column_avx512(W, j), _mm512_set1_ps(x[j])));
  v = _mm512_div_ps(_mm512_mul_ps(v, _mm512_loadu_ps(scale)), _mm512_set1_ps(divisor));
  const __m512i exponent = _mm512_set1_epi32(0x7F800000);
  const __mmask16 finite =
      _mm512_cmpneq_epi32_mask(_mm512_and_si512(_mm512_castps_si512(v), exponent), exponent);
  v = _mm512_mask_blend_ps(finite, _mm512_set1_ps(-std::numeric_limits<float>::infinity()), v);
  if (m == 16)
    _mm512_storeu_ps(out, v);
  else
    _mm512_mask_storeu_ps(out, mask, v);
}

// order_value of 16 floats.
TILEWRIGHT_AVX512 inline __m512i order_values_avx512(__m512 v) {
  const __m512i bits = _mm512_castps_si512(v);
  const __m512i top  = _mm512_set1_epi32(static_cast<int>(0x80000000u));
  const __m512i flip = _mm512_xor_si512(bits, _mm512_or_si512(_mm512_srai_epi32(bits, 31), top));
  return _mm512_mask_add_epi32(
      flip, _mm512_cmpeq_epi32_mask(bits, top), flip, _mm512_set1_epi32(1));
}

TILEWRIGHT_AVX512 void first_pass_values_avx512(const float* e,
                                                const double* sums,
                                                double factor,
                                                std::size_t n,
                                                std::uint32_t* value) {
  const __m512d f        = _mm512_set1_pd(factor);
  const __m512i exponent = _mm512_set1_epi32(0x7F800000);
  std::size_t i          = 0;
  for (; i + 16 <= n; i += 16) {
    const __m512 ev = _mm512_loadu_ps(e + i);
    const __m256 lo = _mm512_castps512_ps256(ev);
    const __m256 hi = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(ev), 1));
    const __m256 sl =
        _mm512_cvtpd_ps(_mm512_add_pd(_mm512_cvtps_pd(lo), _mm512_mul_pd(f, _mm512_loadu_pd(sums + i))));
    const __m256 sh = _mm512_cvtpd_ps(
        _mm512_add_pd(_mm512_cvtps_pd(hi), _mm512_mul_pd(f, _mm512_loadu_pd(sums + i + 8))));
    const __m512 s = _mm512_castpd_ps(_mm512_insertf64x4(
        _mm512_castpd256_pd512(_mm256_castps_pd(sl)), _mm256_castps_pd(sh), 1));
    const __mmask16 finite =
        _mm512_cmpneq_epi32_mask(_mm512_and_si512(_mm512_castps_si512(ev), exponent), exponent);
    _mm512_storeu_si512(value + i, order_values_avx512(_mm512_mask_blend_ps(finite, ev, s)));
  }
  first_pass_values_scalar(e + i, sums + i, factor, n - i, value + i);
}

TILEWRIGHT_AVX512 void group_most_avx512(const std::uint32_t* value,
                                         std::size_t n,
                                         std::size_t groups,
                                         std::uint32_t* most) {
  std::fill(most, most + groups, 0u);
  std::size_t base = 0;
  for (; base + groups <= n; base += groups)
    for (std::size_t g = 0; g < groups; g += 16)
      _mm512_storeu_si512(most + g,
                          _mm512_max_epu32(_mm512_loadu_si512(most + g),
                                           _mm512_loadu_si512(value + base + g)));
  for (std::size_t g = 0; base + g < n; ++g) most[g] = std::max(most[g], value[base + g]);
}

// The selected keys are compressed in a register and stored whole: `out`
// holds n + 8 values.
TILEWRIGHT_AVX512 std::size_t keys_at_least_avx512(const std::uint32_t* value,
                                                   const std::size_t* index,
                                                   std::size_t n,
                                                   std::uint32_t threshold,
                                                   std::uint64_t* out) {
  static_assert(sizeof(std::size_t) == 8, "64-bit indices");
  const __m512i t    = _mm512_set1_epi64(static_cast<long long>(threshold));
  const __m512i low  = _mm512_set1_epi64(0xFFFFFFFFll);
  std::size_t count  = 0;
  std::size_t i      = 0;
  for (; i + 8 <= n; i += 8) {
    const __m512i v =
        _mm512_cvtepu32_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(value + i)));
    const __m512i c   = _mm512_and_si512(_mm512_loadu_si512(index + i), low);
    const __m512i key = _mm512_or_si512(_mm512_slli_epi64(v, 32), _mm512_sub_epi64(low, c));
    const __mmask8 keep = _mm512_cmpge_epu64_mask(v, t);
    _mm512_storeu_si512(out + count, _mm512_maskz_compress_epi64(keep, key));
    count += static_cast<std::size_t>(__builtin_popcount(keep));
  }
  return count + keys_at_least_scalar(value + i, index + i, n - i, threshold, out + count);
}

// While the exponents of the nonzero finite values span at most
// 28 - ceil(log2(count)) binades, each is a whole multiple of the least one's
// unit in the last place and every sum of some of them needs fewer than 53
// bits of such units: every partial sum is exact in double, in any order, so
// the lanes' sums give the sum in order of i. Otherwise it is formed in order.
TILEWRIGHT_AVX512 double finite_sum_avx512(const float* v, std::size_t n, std::size_t* count) {
  const __m512i exponent  = _mm512_set1_epi32(0x7F800000);
  const __m512i magnitude = _mm512_set1_epi32(0x7FFFFFFF);
  const __m512i one       = _mm512_set1_epi32(1);
  __m512d a0 = _mm512_setzero_pd(), a1 = a0;
  __m512i lowest = _mm512_set1_epi32(0xFF), highest = _mm512_setzero_si512();
  std::size_t c = 0, i = 0;
  for (; i + 16 <= n; i += 16) {
    const __m512 x          = _mm512_loadu_ps(v + i);
    const __m512i bits      = _mm512_castps_si512(x);
    const __m512i e         = _mm512_and_si512(bits, exponent);
    const __mmask16 fin     = _mm512_cmpneq_epi32_mask(e, exponent);
    const __mmask16 nonzero = _mm512_mask_test_epi32_mask(fin, bits, magnitude);
    // A subnormal's unit in the last place is that of exponent 1.
    const __m512i ex = _mm512_max_epu32(_mm512_srli_epi32(e, 23), one);
    lowest           = _mm512_mask_min_epu32(lowest, nonzero, lowest, ex);
    highest          = _mm512_mask_max_epu32(highest, nonzero, highest, ex);
    c += static_cast<std::size_t>(__builtin_popcount(fin));
    const __m512 f = _mm512_maskz_mov_ps(fin, x);
    a0             = _mm512_add_pd(a0, _mm512_cvtps_pd(_mm512_castps512_ps256(f)));
    a1             = _mm512_add_pd(
        a1, _mm512_cvtps_pd(_mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(f), 1))));
  }
  std::uint32_t lo = _mm512_reduce_min_epu32(lowest), hi = _mm512_reduce_max_epu32(highest);
  double tail = 0.0;
  for (; i < n; ++i) {
    std::uint32_t b;
    std::memcpy(&b, &v[i], sizeof b);
    if ((b & 0x7F800000u) == 0x7F800000u) continue;
    ++c;
    tail += v[i];
    if ((b & 0x7FFFFFFFu) == 0) continue;
    const std::uint32_t ex = std::max<std::uint32_t>((b >> 23) & 0xFFu, 1u);
    lo                     = std::min(lo, ex);
    hi                     = std::max(hi, ex);
  }
  std::uint32_t bits = 0;
  while ((std::size_t{1} << bits) < c && bits < 28) ++bits;
  if (hi < lo || hi - lo <= 28 - bits) {
    *count = c;
    return _mm512_reduce_add_pd(_mm512_add_pd(a0, a1)) + tail;
  }
  return finite_sum_scalar(v, n, count);
}

const Kernels kAvx2   = {Isa::Avx2,
                         &linear_avx2<false>,
                         &linear_avx2<true>,
                         &linear_block_rows<&linear_avx2<false>, &dot_avx2>,
                         &linear_block_rows<&linear_avx2<true>, &dot_avx2>,
                         &dot_avx2,
                         &interaction_batch_avx2,
                         &whiten_batch_avx2,
                         &block_terms_rows<&dot_avx2>,
                         &block_terms8_scalar,
                         &first_pass_values_scalar,
                         &group_most_scalar,
                         &keys_at_least_scalar,
                         &finite_sum_scalar};
const Kernels kAvx512 = {Isa::Avx512,
                         &linear_avx512<false>,
                         &linear_avx512<true>,
                         &linear_blocks_avx512<false>,
                         &linear_blocks_avx512<true>,
                         &dot_avx512,
                         &interaction_batch_avx512,
                         &whiten_batch_avx512,
                         &block_terms_avx512,
                         &block_terms8_avx512,
                         &first_pass_values_avx512,
                         &group_most_avx512,
                         &keys_at_least_avx512,
                         &finite_sum_avx512};

bool cpu_supports(Isa isa) {
  __builtin_cpu_init();
  switch (isa) {
    case Isa::Avx512: return __builtin_cpu_supports("avx512f") != 0;
    case Isa::Avx2:
      return __builtin_cpu_supports("avx2") != 0 && __builtin_cpu_supports("fma") != 0;
    case Isa::Scalar: return true;
  }
  return false;
}

#endif

}  // namespace

const Kernels* kernels_for(Isa isa) noexcept {
  if (isa == Isa::Scalar) return &kScalar;
#if TILEWRIGHT_X86_DISPATCH
  if (!cpu_supports(isa)) return nullptr;
  return isa == Isa::Avx512 ? &kAvx512 : &kAvx2;
#else
  return nullptr;
#endif
}

const Kernels& kernels() noexcept {
  static const Kernels* const best = [] {
    for (Isa isa : {Isa::Avx512, Isa::Avx2})
      if (const Kernels* k = kernels_for(isa)) return k;
    return &kScalar;
  }();
  return *best;
}

}  // namespace detail
}  // namespace tilewright
