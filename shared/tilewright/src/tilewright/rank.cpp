// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "cache.hpp"
#include "features.hpp"
#include "kernels.hpp"
#include "model_impl.hpp"
#include "stage_timers.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#endif

// Selection-time options, on by default (README.md, Building and testing),
// each off when defined to 0: TW_LEVER_PREFETCH, and TW_LEVER_MEMO, whose
// plan check TW_LEVER_MEMO_CHECK is on wherever assertions are unless it is
// defined to 0 (model_impl.hpp sets their defaults).

namespace tilewright {
namespace detail {

bool valid_hardware(const Hardware& h) noexcept {
  return h.N_CU != 0 && h.lds_capacity != 0 && h.L2_capacity != 0;
}

// A read-only array: the elements of a vector, or their copy in a HotArena.
template <class T>
struct Span {
  using value_type  = T;
  const T* ptr      = nullptr;
  std::size_t count = 0;

  Span() = default;
  template <class A>
  explicit Span(const std::vector<T, A>& v) : ptr(v.data()), count(v.size()) {}
  const T* data() const { return ptr; }
  std::size_t size() const { return count; }
  bool empty() const { return count == 0; }
  const T* begin() const { return ptr; }
  const T* end() const { return ptr + count; }
  const T& operator[](std::size_t i) const { return ptr[i]; }
};

// The arrays of a BlockMatrix (the one of its type holds its values).
struct BlockSpan {
  BlockWeights::Type type = BlockWeights::Type::F32;
  float scale             = 1.0f;
  Span<float> f32;
  Span<std::uint16_t> bf16;
  Span<std::int8_t> int8;

  BlockSpan() = default;
  explicit BlockSpan(const BlockMatrix& m)
      : type(m.type), scale(m.scale), f32(m.f32), bf16(m.bf16), int8(m.int8) {}
  BlockWeights view() const {
    const void* data = type == BlockWeights::Type::F32    ? static_cast<const void*>(f32.data())
                       : type == BlockWeights::Type::Bf16 ? static_cast<const void*>(bf16.data())
                                                          : static_cast<const void*>(int8.data());
    return {type, data, scale};
  }
};

// What rankings read of a cell's CellWeights: the query tower, the
// interaction MLP and their scalars.
struct WeightsView {
  Span<float> q_mean, q_scale, q_lo, q_hi;
  BlockSpan q_w0, q_w2, q_w4;
  Span<float> q_b0, q_b2, q_b4;
  Span<float> x_mean, x_scale, x_lo, x_hi, x_w0, x_b0, x_w2;
  float x_b2        = 0.0f;
  float temperature = 1.0f;

  WeightsView() = default;
  explicit WeightsView(const CellWeights& w)
      : q_mean(w.q_mean)
      , q_scale(w.q_scale)
      , q_lo(w.q_lo)
      , q_hi(w.q_hi)
      , q_w0(w.q_w0)
      , q_w2(w.q_w2)
      , q_w4(w.q_w4)
      , q_b0(w.q_b0)
      , q_b2(w.q_b2)
      , q_b4(w.q_b4)
      , x_mean(w.x_mean)
      , x_scale(w.x_scale)
      , x_lo(w.x_lo)
      , x_hi(w.x_hi)
      , x_w0(w.x_w0)
      , x_b0(w.x_b0)
      , x_w2(w.x_w2)
      , x_b2(w.x_b2)
      , temperature(w.temperature) {}
};

// What rankings read of a PoolKeys' arrays.
struct PoolView {
  Span<std::size_t> first, member_begin, members, key_of;
  Span<KernelShape> shape;
  Span<std::int64_t> attribute_values;
  std::size_t attribute_count = 0;

  PoolView() = default;
  explicit PoolView(const PoolKeys& k)
      : first(k.first)
      , member_begin(k.member_begin)
      , members(k.members)
      , key_of(k.key_of)
      , shape(k.shape)
      , attribute_values(k.attribute_values)
      , attribute_count(k.attribute_count) {}
  const std::int64_t* attributes(std::size_t key) const {
    return attribute_values.data() + key * attribute_count;
  }
};

namespace {

std::size_t tier_mn(std::size_t v) { return v <= 32 ? 0 : v <= 128 ? 1 : v <= 512 ? 2 : 3; }
std::size_t tier_k(std::size_t v) { return v <= 32 ? 0 : v <= 512 ? 1 : 2; }

std::size_t base_index(const Problem& p) {
  return ((tier_mn(p.size.m) * 4 + tier_mn(p.size.n)) * 3 + tier_k(p.size.k)) * 2 +
         (p.batch == 1 ? 0 : 1);
}

std::uint64_t axis_value(char axis, const Problem& p) {
  switch (axis) {
    case 'M': return p.size.m;
    case 'N': return p.size.n;
    case 'K': return p.size.k;
    default: return p.batch;
  }
}

int resolve_from(const Model& model, int node, const Problem& p) noexcept {
  if (node < 0) return -1;
  for (std::size_t step = 0; step <= model.splits.size(); ++step) {
    const Node& nd = model.nodes[static_cast<std::size_t>(node)];
    if (nd.split < 0) return nd.cell;
    const Split& s = model.splits[static_cast<std::size_t>(nd.split)];
    const bool lo =
        s.threshold >= 0 && axis_value(s.axis, p) <= static_cast<std::uint64_t>(s.threshold);
    node = lo ? s.lo : s.hi;
  }
  return -1;
}

int resolve_cell(const Model& model, const Problem& p) noexcept {
  const std::size_t base = base_index(p);
  const int cell         = resolve_from(model, model.base_nodes[base], p);
  if (cell >= 0 || model.format_version < 3) return cell;
  for (std::uint8_t other : model.base_fallbacks[base]) {
    const int c = resolve_from(model, model.base_nodes[other], p);
    if (c >= 0) return c;
  }
  return -1;
}

// Closed ranges of M, N, K and batch (axis order of axis_index); batch 1 is
// excluded when `no_batch_one`.
struct Box {
  std::uint64_t lo[4], hi[4];
  bool no_batch_one;
};

std::size_t axis_index(char axis) {
  return axis == 'M' ? 0 : axis == 'N' ? 1 : axis == 'K' ? 2 : 3;
}

Box base_box(std::size_t base) {
  constexpr std::uint64_t kMax     = ~std::uint64_t{0};
  constexpr std::uint64_t mn_lo[4] = {0, 33, 129, 513}, mn_hi[4] = {32, 128, 512, kMax};
  constexpr std::uint64_t k_lo[3] = {0, 33, 513}, k_hi[3] = {32, 512, kMax};
  const std::size_t batch_tier = base % 2, k = base / 2 % 3, n = base / 6 % 4, m = base / 24;
  Box b;
  b.lo[0]        = mn_lo[m];
  b.hi[0]        = mn_hi[m];
  b.lo[1]        = mn_lo[n];
  b.hi[1]        = mn_hi[n];
  b.lo[2]        = k_lo[k];
  b.hi[2]        = k_hi[k];
  b.lo[3]        = batch_tier == 0 ? 1 : 0;
  b.hi[3]        = batch_tier == 0 ? 1 : kMax;
  b.no_batch_one = batch_tier == 1;
  return b;
}

// Adds to `bounds` the boxes the problems of `box` reach below `node`, as
// resolve_from routes them; returns whether every one of them reaches a cell.
bool walk_bounds(const Model& model,
                 int node,
                 Box box,
                 std::size_t steps,
                 std::vector<CellBounds>& bounds) {
  if (node < 0 || steps > model.splits.size()) return false;
  const Node& nd = model.nodes[static_cast<std::size_t>(node)];
  if (nd.split < 0) {
    if (nd.cell < 0) return false;
    CellBounds& b = bounds[static_cast<std::size_t>(nd.cell)];
    b.reached     = true;
    b.m_lo        = std::min(b.m_lo, box.lo[0]);
    b.n_lo        = std::min(b.n_lo, box.lo[1]);
    b.k_lo        = std::min(b.k_lo, box.lo[2]);
    b.m_hi        = std::max(b.m_hi, box.hi[0]);
    b.n_hi        = std::max(b.n_hi, box.hi[1]);
    b.k_hi        = std::max(b.k_hi, box.hi[2]);
    b.batch_one   = b.batch_one || (!box.no_batch_one && box.lo[3] <= 1 && 1 <= box.hi[3]);
    b.batch_many  = b.batch_many || box.hi[3] > 1;
    return true;
  }
  const Split& s       = model.splits[static_cast<std::size_t>(nd.split)];
  const std::size_t ax = axis_index(s.axis);
  if (s.threshold < 0) return walk_bounds(model, s.hi, box, steps + 1, bounds);
  const std::uint64_t t = static_cast<std::uint64_t>(s.threshold);
  bool all              = true;
  if (box.lo[ax] <= t) {
    Box lo    = box;
    lo.hi[ax] = std::min(lo.hi[ax], t);
    all       = walk_bounds(model, s.lo, lo, steps + 1, bounds) && all;
  }
  if (box.hi[ax] > t) {
    Box hi    = box;
    hi.lo[ax] = std::max(hi.lo[ax], t + 1);
    all       = walk_bounds(model, s.hi, hi, steps + 1, bounds) && all;
  }
  return all;
}

// A key of embedding term `v` (finite or -inf) of candidate `c` that is larger
// exactly when the candidate is better: a larger term, or an equal one and a
// smaller index. -0 and +0 are equal terms.
inline std::uint64_t order_key(float v, std::size_t c) {
  std::uint32_t bits;
  std::memcpy(&bits, &v, sizeof bits);
  const std::uint32_t ordered =
      (bits ^ (static_cast<std::uint32_t>(static_cast<std::int32_t>(bits) >> 31) | 0x80000000u)) +
      (bits == 0x80000000u ? 1u : 0u);
  return (std::uint64_t{ordered} << 32) | (0xFFFFFFFFull - static_cast<std::uint32_t>(c));
}

inline std::size_t order_key_index(std::uint64_t key) {
  return static_cast<std::size_t>(0xFFFFFFFFull - (key & 0xFFFFFFFFull));
}

// Moves the `k` largest of the `n` distinct values at `v` to its first `k`
// (in no order), 0 < k <= n; `spare` holds n values. The partitions do not
// branch on the values, whose order is new to every ranking.
void select_largest(std::uint64_t* v, std::size_t n, std::size_t k, std::uint64_t* spare) {
  std::size_t lo = 0, hi = n;
  while (hi - lo > 32) {
    const std::uint64_t a = v[lo], b = v[lo + (hi - lo) / 2], c = v[hi - 1];
    const std::uint64_t pivot = std::max(std::min(a, b), std::min(std::max(a, b), c));
    std::size_t front = 0, back = hi - lo;
    for (std::size_t i = lo; i < hi; ++i) {
      const std::uint64_t x = v[i];
      const bool above      = x > pivot;
      spare[front]          = x;
      spare[back - 1]       = x;
      front += above ? 1 : 0;
      back -= above ? 0 : 1;
    }
    std::copy(spare, spare + (hi - lo), v + lo);
    const std::size_t mid = lo + front;
    if (mid == k) return;
    if (mid > k)
      hi = mid;
    else
      lo = mid;
  }
  std::nth_element(v + lo, v + (k - 1), v + hi, std::greater<std::uint64_t>());
}

inline void prefetch(const void* p) {
#if defined(__GNUC__) || defined(__clang__)
  __builtin_prefetch(p);
#else
  (void)p;
#endif
}

#if TW_LEVER_PREFETCH
// Every cache line of the `bytes` bytes at `p`.
inline void prefetch_bytes(const void* p, std::size_t bytes) {
  if (p == nullptr || bytes == 0) return;
  const std::uintptr_t end = reinterpret_cast<std::uintptr_t>(p) + bytes;
  for (std::uintptr_t at = reinterpret_cast<std::uintptr_t>(p) & ~std::uintptr_t{63}; at < end;
       at += 64)
    prefetch(reinterpret_cast<const void*>(at));
}

template <class V>
inline void prefetch_vector(const V& v) {
  prefetch_bytes(v.data(), v.size() * sizeof(typename V::value_type));
}

template <class B>
inline void prefetch_blocks(const B& m) {
  prefetch_vector(m.f32);
  prefetch_vector(m.bf16);
  prefetch_vector(m.int8);
}

// The first and the last cache line of an element of `size` bytes at `p`,
// which are all of its lines only when it spans at most two (a `Config` may
// span three).
inline void prefetch_object(const void* p, std::size_t size) {
  prefetch(p);
  prefetch(static_cast<const char*>(p) + size - 1);
}
#endif

bool finite(float v) {
  std::uint32_t bits;
  std::memcpy(&bits, &v, sizeof bits);
  return (bits & 0x7F800000u) != 0x7F800000u;
}

bool finite(double v) {
  std::uint64_t bits;
  std::memcpy(&bits, &v, sizeof bits);
  return (bits & 0x7FF0000000000000ull) != 0x7FF0000000000000ull;
}

// NaN stays NaN.
inline float clamp_to(float v, float lo, float hi) { return std::min(std::max(v, lo), hi); }

template <class V>
void whiten(const float* f,
            const V& mean,
            const V& scale,
            const V& lo,
            const V& hi,
            std::size_t n,
            float* out) {
  if (lo.empty()) {
    for (std::size_t j = 0; j < n; ++j) out[j] = (f[j] - mean[j]) / scale[j];
    return;
  }
  for (std::size_t j = 0; j < n; ++j) out[j] = (clamp_to(f[j], lo[j], hi[j]) - mean[j]) / scale[j];
}

void whiten_item(const float* f, const CellWeights& w, std::size_t n, float* out) {
  const bool clip = !w.i_lo.empty();
  for (std::size_t j = 0; j < n; ++j) {
    const float d = (clip ? clamp_to(f[j], w.i_lo[j], w.i_hi[j]) : f[j]) - w.i_mean[j];
    out[j] = w.i_constant[j] != 0 && std::fabs(d) > 2.0f * w.i_std[j] ? 0.0f : d / w.i_scale[j];
  }
}

void query_embedding(const Kernels& k,
                     const Cell& cell,
                     const WeightsView& w,
                     const float* q_feat,
                     std::size_t q_dim,
                     float* norm,
                     float* h0,
                     float* h2,
                     float* q_emb) {
  whiten(q_feat, w.q_mean, w.q_scale, w.q_lo, w.q_hi, q_dim, norm);
  const std::size_t h = cell.hidden_dim;
  k.linear_blocks_relu(w.q_w0.view(), w.q_b0.data(), norm, h, q_dim, h0);
  k.linear_blocks_relu(w.q_w2.view(), w.q_b2.data(), h0, h, h, h2);
  k.linear_blocks(w.q_w4.view(), w.q_b4.data(), h2, cell.embed_dim, h, q_emb);
}

void item_embedding(const Kernels& k,
                    const Cell& cell,
                    const CellWeights& w,
                    const float* i_feat,
                    std::size_t i_dim,
                    float* norm,
                    float* hidden,
                    float* i_emb) {
  whiten_item(i_feat, w, i_dim, norm);
  k.linear_blocks_relu(w.i_w0.view(), w.i_b0.data(), norm, cell.hidden_dim, i_dim, hidden);
  k.linear_blocks(w.i_w2.view(), w.i_b2.data(), hidden, cell.embed_dim, cell.hidden_dim, i_emb);
}

bool whitelisted(const Model& model, const Cell& cell, const Config& c, const std::int64_t* attrs) {
  const Signature s = signature_of(c);
  if (std::find(cell.signatures.begin(), cell.signatures.end(), s) != cell.signatures.end())
    return true;
  if (cell.view_key_hashes.empty()) return false;
  std::uint64_t key[kMaxViewKeySize];
  model.catalog->view_key(model, c, attrs, key);
  return std::binary_search(cell.view_key_hashes.begin(),
                            cell.view_key_hashes.end(),
                            view_key_hash(key, model.view_key_size));
}

// Whether the view-key hash of `c` is one of `hashes` (ascending).
bool hash_listed(const Model& model,
                 const Config& c,
                 const std::int64_t* attrs,
                 const std::vector<std::uint64_t>& hashes) {
  std::uint64_t key[kMaxViewKeySize];
  model.catalog->view_key(model, c, attrs, key);
  return std::binary_search(hashes.begin(), hashes.end(), view_key_hash(key, model.view_key_size));
}

bool has_whitelist(const Model& model, const Cell& cell) {
  return model.whitelist_tier && (!cell.signatures.empty() || !cell.view_key_hashes.empty());
}

// The view-key hashes of the keys of `keys`, ascending.
std::vector<std::uint64_t> pool_view_hashes(const Model& model,
                                            const std::vector<Config>& configs,
                                            const PoolKeys& keys) {
  std::vector<std::uint64_t> hashes;
  hashes.reserve(keys.first.size());
  std::uint64_t value[kMaxViewKeySize];
  for (std::size_t key = 0; key < keys.first.size(); ++key) {
    model.catalog->view_key(model, configs[keys.first[key]], keys.attributes(key), value);
    hashes.push_back(view_key_hash(value, model.view_key_size));
  }
  std::sort(hashes.begin(), hashes.end());
  return hashes;
}

// The drift fallback's trigger: whether a pool whose keys have the view-key
// hashes `pool` (ascending) serves `cell` degraded. Of the cell's whitelisted
// view keys that the model lists as trained (every one without the gate), the
// pool must hold a config of at least drift_keep_ppm millionths. Adds the
// trained whitelisted keys the pool lacks to *missing when non-null. Reads
// nothing of a problem, a context or the order of the pool.
bool drift_degraded(const Model& model,
                    const Cell& cell,
                    const std::vector<std::uint64_t>& pool,
                    std::uint64_t* missing = nullptr) {
  if (model.drift_keep_ppm == 0) return false;
  std::uint64_t total = 0, present = 0;
  const std::vector<std::uint64_t>& listed = cell.view_key_hashes;  // ascending
  for (std::size_t i = 0; i < listed.size(); ++i) {
    const std::uint64_t h = listed[i];
    if (i > 0 && h == listed[i - 1]) continue;
    if (model.trained_key_gate &&
        !std::binary_search(model.trained_keys.begin(), model.trained_keys.end(), h))
      continue;
    ++total;
    if (std::binary_search(pool.begin(), pool.end(), h)) ++present;
  }
  const bool degraded = total > 0 && present * std::uint64_t{kMaxDriftKeepPpm} <
                                         std::uint64_t{model.drift_keep_ppm} * total;
  if (degraded && missing != nullptr) *missing += total - present;
  return degraded;
}

// The stand-ins that join the whitelist of `cell` on a pool whose keys have
// the view-key hashes `pool` (ascending): for each of the cell's whitelisted
// view keys the model lists as trained of which the pool holds no config, in
// ascending order of the keys, the first stand-in its record names that the
// pool holds and that no earlier missing key took; so at most one per missing
// key. Their view-key hashes, ascending. Adds the trained whitelisted keys the
// pool lacks to *missing when non-null. Reads nothing of a problem, a context
// or the order of the pool.
std::vector<std::uint64_t> active_standins(const Model& model,
                                           std::size_t cell,
                                           const std::vector<std::uint64_t>& pool,
                                           std::uint64_t* missing = nullptr) {
  std::vector<std::uint64_t> out;
  if (model.standins.empty()) return out;
  const StandInList* record                = model.standins.data() + model.standin_begin[cell];
  const StandInList* const end             = model.standins.data() + model.standin_begin[cell + 1];
  const std::vector<std::uint64_t>& listed = model.cells[cell].view_key_hashes;  // ascending
  const auto held                          = [&](std::uint64_t h) {
    return std::binary_search(pool.begin(), pool.end(), h);
  };
  for (std::size_t i = 0; i < listed.size(); ++i) {
    const std::uint64_t h = listed[i];
    if ((i > 0 && h == listed[i - 1]) || held(h)) continue;
    if (!std::binary_search(model.trained_keys.begin(), model.trained_keys.end(), h)) continue;
    if (missing != nullptr) ++*missing;
    while (record != end && record->key < h) ++record;
    if (record == end || record->key != h) continue;
    for (std::uint8_t j = 0; j < record->n; ++j) {
      const std::uint64_t s = record->keys[j];
      if (held(s) && std::find(out.begin(), out.end(), s) == out.end()) {
        out.push_back(s);
        break;
      }
    }
  }
  std::sort(out.begin(), out.end());
  return out;
}

}  // namespace

// What a ranking writes to `results`: its first `limit` scored configs and,
// with `unscored`, then every other config in input order.
struct Output {
  std::vector<Result>& results;
  std::size_t limit;
  bool unscored;
};

namespace {

void write_unscored(std::size_t n, const Output& out) {
  out.results.clear();
  if (!out.unscored) return;
  out.results.reserve(n);
  for (std::size_t j = 0; j < n; ++j) out.results.push_back(Result{j, 0.0, false});
}

void log_pick(const Problem& p,
              const Cell& cell,
              const Config& top,
              float score,
              std::size_t top_index,
              std::size_t n) {
  std::fprintf(stderr,
               "[TILEWRIGHT_PICK] m=%zu n=%zu k=%zu b=%zu tA=%c tB=%c leaf=%s "
               "top1_sig=(mt_m=%zu,mt_n=%zu,mt_k=%zu,mi_m=%zu,mi_n=%zu,"
               "mi_k=%zu,cha=%d,chb=%d) top1_score=%f top1_index=%zu n_configs=%zu\n",
               p.size.m,
               p.size.n,
               p.size.k,
               p.batch,
               (p.a_transpose == Transpose::T ? 'T' : 'N'),
               (p.b_transpose == Transpose::T ? 'T' : 'N'),
               cell.label.c_str(),
               top.mt.m,
               top.mt.n,
               top.mt.k,
               top.mi.m,
               top.mi.n,
               top.mi.k,
               top.cache_hints_a,
               top.cache_hints_b,
               static_cast<double>(score),
               top_index,
               n);
  std::fflush(stderr);
}

// Unrelated odd constants: multipliers in arithmetic progression would make keys
// that differ by small integers such as (1, -2, 1) collide.
constexpr std::uint64_t kKeyMultipliers[16] = {0x9E3779B97F4A7C15ull,
                                               0xC2B2AE3D27D4EB4Full,
                                               0x165667B19E3779F9ull,
                                               0xD6E8FEB86659FD93ull,
                                               0xFF51AFD7ED558CCDull,
                                               0xC4CEB9FE1A85EC53ull,
                                               0x94D049BB133111EBull,
                                               0xBF58476D1CE4E5B9ull,
                                               0x2545F4914F6CDD1Dull,
                                               0x9FB21C651E98DF25ull,
                                               0xA0761D6478BD642Full,
                                               0xE7037ED1A0B428DBull,
                                               0x8EBC6AF09C88C6E3ull,
                                               0x589965CC75374CC3ull,
                                               0x1D8E4E27C47D124Full,
                                               0xD1B54A32D192ED03ull};

std::uint64_t hash_key(const std::uint64_t* key, std::size_t n) {
  std::uint64_t h = 0;
  for (std::size_t i = 0; i < n; ++i) {
    if (i > 0 && i % 16 == 0) h = (h ^ (h >> 31)) * 0xBF58476D1CE4E5B9ull;
    h += key[i] * kKeyMultipliers[i % 16];
  }
  h ^= h >> 33;
  h *= 0xFF51AFD7ED558CCDull;
  h ^= h >> 33;
  h *= 0xC4CEB9FE1A85EC53ull;
  return h ^ (h >> 33);
}

bool same_names(const std::vector<Attribute>& a, const std::vector<Attribute>& b) {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i)
    if (a[i].name != b[i].name) return false;
  return true;
}

void check_attributes(const std::vector<Config>& configs) {
  std::vector<const std::string*> names;
  const std::vector<Attribute>* valid = nullptr;
  for (std::size_t ci = 0; ci < configs.size(); ++ci) {
    const std::vector<Attribute>& attributes = configs[ci].attributes;
    if (attributes.empty() || (valid != nullptr && same_names(*valid, attributes))) continue;
    names.clear();
    for (const Attribute& a : attributes) {
      if (a.name.empty())
        throw std::invalid_argument("tilewright: config " + std::to_string(ci) +
                                    " has an attribute with an empty name");
      names.push_back(&a.name);
    }
    std::sort(names.begin(), names.end(), [](const std::string* a, const std::string* b) {
      return *a < *b;
    });
    const auto dup = std::adjacent_find(
        names.begin(), names.end(), [](const std::string* a, const std::string* b) {
          return *a == *b;
        });
    if (dup != names.end())
      throw std::invalid_argument("tilewright: config " + std::to_string(ci) +
                                  " has more than one attribute named '" + **dup + "'");
    valid = &attributes;
  }
}

// The workgroups one cluster of `c` holds: the product of its cluster_dim_x,
// cluster_dim_y and cluster_dim_z attributes, each at least 1; 1 without them.
std::size_t cluster_workgroups(const Config& c) {
  std::size_t size = 1;
  for (const Attribute& a : c.attributes)
    if (a.name == "cluster_dim_x" || a.name == "cluster_dim_y" || a.name == "cluster_dim_z")
      size *= static_cast<std::size_t>(std::max<std::int64_t>(a.value, 1));
  return size;
}

// The positions of the configs whose clusters hold at most `wgp_per_se`
// workgroups, of the configs with `cluster` workgroups per cluster.
std::vector<std::size_t> fitting_positions(const std::vector<std::size_t>& cluster,
                                           std::size_t wgp_per_se) {
  std::vector<std::size_t> position;
  position.reserve(cluster.size());
  for (std::size_t i = 0; i < cluster.size(); ++i)
    if (cluster[i] <= wgp_per_se) position.push_back(i);
  return position;
}

// The results of a ranking of the configs at `position` as results of the
// whole pool of `n` configs: their own indices, and with `every` the
// configs the ranking left out unscored, in input order, after its scored
// results (its unscored ones among them).
void widen_results(std::vector<Result>& results,
                   const std::vector<std::size_t>& position,
                   std::size_t n,
                   bool every) {
  for (Result& r : results) r.config_index = position[r.config_index];
  if (!every) return;
  std::vector<char> scored(n, 0);
  std::size_t kept = 0;
  for (const Result& r : results)
    if (r.scored) {
      scored[r.config_index] = 1;
      ++kept;
    }
  results.resize(kept);
  results.reserve(n);
  for (std::size_t j = 0; j < n; ++j)
    if (scored[j] == 0) results.push_back(Result{j, 0.0, false});
}

// The prior of the configs at `position` of a pool of `n`, or null for a
// null prior; a prior must hold one value per config of the pool.
const std::vector<double>* fitting_prior(const std::vector<double>* prior,
                                         const std::vector<std::size_t>& position,
                                         std::size_t n,
                                         std::vector<double>& storage) {
  if (prior == nullptr) return nullptr;
  if (prior->size() != n)
    throw std::invalid_argument("tilewright: the prior holds " + std::to_string(prior->size()) +
                                " values for " + std::to_string(n) + " configs");
  storage.clear();
  storage.reserve(position.size());
  for (const std::size_t p : position) storage.push_back((*prior)[p]);
  return &storage;
}

void note_cluster_fit(std::size_t wgp_per_se, std::size_t left_out, std::size_t n) {
  if (!env_knobs().diag) return;
  std::fprintf(stderr,
               "[TILEWRIGHT_DIAG CLUSTER_FIT] wgp_per_se=%zu: %zu of %zu configs with larger "
               "clusters left out\n",
               wgp_per_se,
               left_out,
               n);
  std::fflush(stderr);
}

// Ascending, with every non-finite value after every finite one.
bool prior_before(double a, double b) {
  const bool fa = finite(a), fb = finite(b);
  if (fa != fb) return fa;
  return fa && a < b;
}

}  // namespace

constexpr std::uint32_t kNoSlot = ~std::uint32_t{0};

// Pool data a CandidateSet keeps for one cell, per view key: the cell's
// whitelisted keys with their item embeddings and, with `all_keys`, the item
// embeddings of the other keys. With a trained-key gate, `whitelist_keys`,
// `possible` and `plain` hold trained keys only.
struct CellCache {
  // The cell's own whitelisted keys (the first `n_shortlisted`), then the
  // keys of the stand-ins that join its whitelist on the pool; ascending
  // within each part.
  std::vector<std::size_t> whitelist_keys;
  std::size_t n_shortlisted = 0;
  std::vector<std::uint32_t> slot;   // per key: its row of whitelist_emb, or kNoSlot
  std::vector<float> whitelist_emb;  // whitelist_keys x embed_dim
  // PoolKeys::views() x embed_dim in the BlockWeights layout (fp32); rows of
  // the views outside the cell's own whitelist, which admits or rejects a
  // view as a whole, its stand-ins' views among them: a tier that is not the
  // whitelist ranks those like any other key.
  std::vector<float> other_emb;
  bool all_keys = false;
  // With `pruned`, the keys never_feasible keeps for the cell, ascending:
  // all of them, and those without a cache hint; every other key fails the
  // rules for every problem the cell scores.
  std::vector<std::uint32_t> possible, plain;
  // Per key of `possible`: what the non-temporal rule reads.
  struct Possible {
    std::uint64_t mt_m, mt_n;
    std::uint16_t mt_k_low;  // mt_k % 1024
    std::uint8_t hints;      // hint_class
    std::uint8_t family;     // KernelShape::family
  };
  std::vector<Possible> possible_shape;
  PlainBounds plain_bounds, hinted_bounds;  // of the keys without, with a cache hint
  std::size_t plain_configs = 0;            // configs of the keys of `plain`
  std::size_t hinted_keys   = 0;
  bool pruned               = false;

  // Read only where the family-wise non-temporal rule applies, so they follow
  // the fields every ranking reads. With `pruned`, the kept members of
  // families without a hint-free member, ascending, the union of them and
  // `plain`, and their configs.
  std::vector<std::uint32_t> kept_hinted, plain_and_kept;
  std::size_t kept_configs = 0;
  // With `all_keys`, the rows of other_emb of the views of `kept_hinted` again,
  // contiguous in ascending view order (kept_emb, BlockWeights layout), and
  // per view its row there or kNoSlot; empty without such views. They are
  // scattered over other_emb, so a cascade reads them here.
  std::vector<std::uint32_t> kept_row;
  std::vector<float> kept_emb;
  std::size_t kept_views = 0;
};

inline std::size_t cache_bytes(const CellCache& c) noexcept {
  return sizeof(CellCache) + c.whitelist_keys.size() * sizeof(std::size_t) +
         (c.slot.size() + c.possible.size() + c.plain.size() + c.kept_hinted.size() +
          c.plain_and_kept.size() + c.kept_row.size()) *
             sizeof(std::uint32_t) +
         c.possible_shape.size() * sizeof(CellCache::Possible) +
         (c.whitelist_emb.size() + c.other_emb.size() + c.kept_emb.size()) * sizeof(float);
}

// What rankings read of a CellCache's whitelist.
struct WhitelistView {
  Span<std::size_t> keys;
  std::size_t n_shortlisted = 0;
  Span<std::uint32_t> slot;
  Span<float> emb;

  WhitelistView() = default;
  explicit WhitelistView(const CellCache& c)
      : keys(c.whitelist_keys)
      , n_shortlisted(c.n_shortlisted)
      , slot(c.slot)
      , emb(c.whitelist_emb) {}
};

struct HotCell {
  WhitelistView whitelist;
  WeightsView weights;
};

// What whitelist-tier rankings read of a prepared CandidateSet, copied by
// CandidateSet::prepare() into one block of allocate_huge_pages in the order
// a ranking reads it: this header, a HotCell per model cell, the pool's
// arrays and its kernel part (inter_kernel, written once the kernel part is
// built), then per cell its whitelist keys and slots, its tensors and its
// whitelist embeddings. Bitwise copies that never change; the vectors they
// copy stay the owners for every other use. The block lives as long as the
// CandidateSet, outside the cache limit.
struct HotArena {
  const PoolKeys* keys = nullptr;  // what `pool` copies
  PoolView pool;
  const HotCell* cells          = nullptr;
  float* inter_kernel           = nullptr;
  std::size_t inter_kernel_size = 0;
};

// The item embedding of `key` (its row of `wl`, the whitelist of `c`), or of
// its view in `row` when outside the whitelist.
inline const float* cached_embedding(const WhitelistView& wl,
                                     const CellCache& c,
                                     const PoolKeys& keys,
                                     std::size_t key,
                                     std::size_t embed_dim,
                                     float* row) {
  const std::uint32_t s = wl.slot[key];
  if (s != kNoSlot) return &wl.emb[s * embed_dim];
  const std::size_t v = keys.view(key);
  const float* at     = &c.other_emb[(v / 16 * embed_dim) * 16 + v % 16];
  for (std::size_t j = 0; j < embed_dim; ++j) row[j] = at[j * 16];
  return row;
}

class CellCacheSource {
 public:
  virtual ~CellCacheSource() = default;
  // The cache of `cell`, built with its weights `w` when absent; with
  // `all_keys`, one that holds every key's embedding.
  virtual std::shared_ptr<const CellCache> cache(std::size_t cell,
                                                 const CellWeights& w,
                                                 bool all_keys) const = 0;
  // FeatureCatalog::inter_kernel of every key (keys x inter_kernel_dim) for
  // the data types of `p` and the device `hw`, or nullptr when they are not
  // the ones the pool's values were computed for.
  virtual const float* inter_kernel(const Problem& p, const HwView& hw) const = 0;
  // The source's HotArena, once published (release) by CandidateSet::prepare().
  mutable std::atomic<const HotArena*> hot_arena{nullptr};
  // Per model cell, whether the model's drift fallback serves it degraded on
  // the source's pool (drift_degraded); empty for a model without it. Set
  // once, before the source ranks.
  std::vector<unsigned char> drift;
  // Per model cell, the view-key hashes of the stand-ins that join its
  // whitelist on the source's pool (active_standins); empty for a model
  // without them. Set once, before the source ranks.
  std::vector<std::vector<std::uint64_t>> standins;
#if TW_LEVER_MEMO
  // Distinct for every source of the process, so that a ranking remembered
  // for one never answers for another built at the same address.
  const std::uint64_t serial = next_serial();

 private:
  static std::uint64_t next_serial() {
    static std::atomic<std::uint64_t> count{0};
    return count.fetch_add(1, std::memory_order_relaxed) + 1;
  }
#endif
};

namespace {

// The scratch arrays of one thread (Scratch), carved at 64-byte boundaries (the
// batched kernels load whole rows of kBatch floats; a row that straddles cache
// lines costs a split load per weight) from one block of allocate_huge_pages
// that the thread's first ranking takes; what does not fit, or every array of
// a thread that cannot have the block, comes from the heap, one cache line past
// a tag that deallocate() checks. A carving goes back to the block only when it
// is the last.
class ScratchBlock {
 public:
  static constexpr std::size_t kBytes = std::size_t{1} << 21;

  ScratchBlock()                               = default;
  ScratchBlock(const ScratchBlock&)            = delete;
  ScratchBlock& operator=(const ScratchBlock&) = delete;
  ~ScratchBlock() { free_huge_pages(base_, kBytes); }

  void* allocate(std::size_t bytes) {
    if (!tried_) {
      tried_ = true;
      try {
        base_ = static_cast<char*>(allocate_huge_pages(kBytes));
      } catch (const std::bad_alloc&) { base_ = nullptr; }
    }
    const std::size_t at = (used_ + 63) & ~std::size_t{63};
    if (base_ != nullptr && at <= kBytes && bytes <= kBytes - at) {
      used_ = at + bytes;
      return base_ + at;
    }
    if (bytes > std::numeric_limits<std::size_t>::max() - kTagBytes) throw std::bad_alloc();
    auto* const tag = static_cast<std::uintptr_t*>(::operator new(bytes + kTagBytes, kLine));
    tag[0]          = kHeapTag ^ reinterpret_cast<std::uintptr_t>(tag);
    tag[1]          = bytes;
    return reinterpret_cast<char*>(tag) + kTagBytes;
  }

  // Stops the process on memory that is neither in this thread's block nor a
  // heap array, such as an array carved from another thread's block, which
  // the heap never handed out and must not take: std::abort(), or a fault
  // reading the tag when that array starts its block or its thread has
  // exited.
  void deallocate(void* p, std::size_t bytes) noexcept {
    const std::uintptr_t at   = reinterpret_cast<std::uintptr_t>(p);
    const std::uintptr_t base = reinterpret_cast<std::uintptr_t>(base_);
    if (base_ != nullptr && at >= base && at - base < kBytes) {
      if (at - base + bytes == used_) used_ = at - base;
      return;
    }
    if (p == nullptr) return;
    auto* const tag = reinterpret_cast<std::uintptr_t*>(static_cast<char*>(p) - kTagBytes);
    if (tag[0] != (kHeapTag ^ reinterpret_cast<std::uintptr_t>(tag)) || tag[1] != bytes)
      std::abort();
    ::operator delete(tag, kLine);
  }

 private:
  static constexpr std::align_val_t kLine{64};
  // A heap array's tag, the line before it: kHeapTag XOR the tag's address,
  // then the array's size in bytes.
  static constexpr std::size_t kTagBytes   = 64;
  static constexpr std::uintptr_t kHeapTag = static_cast<std::uintptr_t>(0x7477736372617463ull);

  char* base_       = nullptr;
  std::size_t used_ = 0;
  bool tried_       = false;
};

ScratchBlock& scratch_block() {
  thread_local ScratchBlock block;
  return block;
}

// The allocator of the scratch arrays. It holds no state: deallocate() gives
// memory back to the calling thread's block, or to the heap when it lies
// outside that block. That is right because the arrays are members of the
// thread's own Scratch, each freed by the thread that allocated it. An array
// carved from one thread's block and freed or grown by another would give the
// heap memory it never handed out; ScratchBlock::deallocate() stops the
// process instead.
template <class T>
struct ScratchAllocator {
  using value_type   = T;
  ScratchAllocator() = default;
  template <class U>
  ScratchAllocator(const ScratchAllocator<U>&) noexcept {}
  T* allocate(std::size_t n) { return static_cast<T*>(scratch_block().allocate(n * sizeof(T))); }
  void deallocate(T* p, std::size_t n) noexcept { scratch_block().deallocate(p, n * sizeof(T)); }
  template <class U>
  bool operator==(const ScratchAllocator<U>&) const noexcept {
    return true;
  }
  template <class U>
  bool operator!=(const ScratchAllocator<U>&) const noexcept {
    return false;
  }
};
template <class T>
using ScratchVector = std::vector<T, ScratchAllocator<T>>;
using BatchBuffer   = ScratchVector<float>;

// Working storage of rank_in_cell, kept per thread so that a ranking call
// does not allocate once the buffers have grown to the pool's size. The
// per-key marks hold values of the call's epoch, so no call clears them:
// feasible[key] is 2 * epoch (infeasible) or 2 * epoch + 1 (feasible) once
// evaluated, in_tier1[key], scored[key] and listed[view] equal epoch when set
// (listed is sized only once a pool splits by launch key).
struct Scratch {
  static constexpr std::uint32_t kMaxEpoch = 0x7FFFFFFFu;
  std::uint32_t epoch                      = 0;
  ScratchVector<std::uint32_t> feasible, in_tier1, scored, listed;
  ScratchVector<std::size_t> tier1, tier2, order, ranked, run, views;
  ScratchVector<std::uint32_t> passing;
  ScratchVector<float> score, emb, q_feat, i_feat, x_feat, x_problem, norm, q_emb, i_emb, h0, h2;
  ScratchVector<LaunchPlan> plans;
  ScratchVector<std::uint64_t> ordered, spare;
  BatchBuffer x_batch, h_batch;
#if TW_LEVER_MEMO
  // The thread's last ranking whose scored tier was a cell whitelist alone,
  // with the stand-ins that joined it: its scores stay in `score`, its tier
  // in `tier1`, the launch plans the scores read in `plans` (one per key of
  // `tier1`), and scored[key] == `epoch` marks the keys with a finite score.
  // A ranking of the same problem over the same pool and launch model that
  // would score the same tier (min_scored at most `survivor_configs`, the
  // configs of the whitelist's own keys in the tier, above which tier 2 is
  // built; no prior) orders those scores instead of computing them again,
  // whether or not the two rankings belong to one call of the integration.
  // That is exact while the launch model plans each config alike for equal
  // problems and contexts, as the scores were computed with its earlier
  // plans; TW_LEVER_MEMO_CHECK asks it again and ranks afresh when a plan
  // differs.
  struct Memo {
    bool valid                   = false;
    const void* source           = nullptr;
    std::uint64_t serial         = 0;
    const Model* model           = nullptr;
    const PoolKeys* keys         = nullptr;
    const LaunchModel* launch    = nullptr;  // the pool's, whether or not it was asked
    bool planned                 = false;    // the remembered ranking asked it for plans
    std::size_t cell             = 0;
    std::size_t survivor_configs = 0;
    std::uint32_t epoch          = 0;
    Problem problem;
    Hardware hardware;
    ExecutionContext context;
    MemoCounts counts;
  } memo;
#endif

  // Constructing the thread's ScratchBlock here, before this constructor
  // completes, destroys it after the scratch when the thread exits
  // (thread_local objects are destroyed in the reverse order of their
  // construction), so the arrays are always freed into a live block.
  Scratch() { scratch_block(); }

  // The epoch of a new call over `nk` keys.
  std::uint32_t next_epoch(std::size_t nk) {
    if (feasible.size() < nk) {
      feasible.resize(nk, 0);
      in_tier1.resize(nk, 0);
      scored.resize(nk, 0);
    }
    if (epoch >= kMaxEpoch) {
      for (ScratchVector<std::uint32_t>* v : {&feasible, &in_tier1, &scored, &listed})
        std::fill(v->begin(), v->end(), 0u);
      epoch = 0;
    }
    return ++epoch;
  }
};

Scratch& scratch() {
  thread_local Scratch s;
  return s;
}

#if TW_LEVER_MEMO
// Whether the remembered ranking's inputs equal `p`, `h` and `c`, every field
// of each. The bindings name every field once, so that a field added to
// Problem, Dim3, Hardware, DeviceDescriptor or ExecutionContext stops this
// from compiling until a binding names it. The build cannot tell whether the field is compared:
// compare it here too, and give it its own change in tests/test_levers.cpp.
bool same_ranking_inputs(const Scratch::Memo& m,
                         const Problem& p,
                         const Hardware& h,
                         const ExecutionContext& c) {
  [[maybe_unused]] const auto& [size, batch, at, bt, a_dt, b_dt, c_dt, d_dt, mi_dt, lda, ldb, ldc,
                                ldd, stride_a, stride_b, stride_c, stride_d] = p;
  [[maybe_unused]] const auto& [size_m, size_n, size_k]                      = p.size;
  [[maybe_unused]] const auto& [n_cu, lds, l2, device]                       = h;
  [[maybe_unused]] const auto& [cus, xccs, lds_bytes, l2_bytes, memory_clock, memory_bus, engine_clock,
                                se_per_xcc, wgp_per_se, memory_partitions, llc_bytes] = h.device;
  [[maybe_unused]] const auto& [cu_budget, schedule, uso, workspace] = c;

  const Problem& q          = m.problem;
  const DeviceDescriptor& e = m.hardware.device;
  const DeviceDescriptor& d = h.device;
  return q.size.m == p.size.m && q.size.n == p.size.n && q.size.k == p.size.k &&
         q.batch == p.batch && q.a_transpose == p.a_transpose && q.b_transpose == p.b_transpose &&
         q.a_dtype == p.a_dtype && q.b_dtype == p.b_dtype && q.c_dtype == p.c_dtype &&
         q.d_dtype == p.d_dtype && q.mi_dtype == p.mi_dtype && q.lda == p.lda && q.ldb == p.ldb &&
         q.ldc == p.ldc && q.ldd == p.ldd && q.stride_a == p.stride_a &&
         q.stride_b == p.stride_b && q.stride_c == p.stride_c && q.stride_d == p.stride_d &&
         m.hardware.N_CU == h.N_CU && m.hardware.lds_capacity == h.lds_capacity &&
         m.hardware.L2_capacity == h.L2_capacity && e.cus == d.cus && e.xccs == d.xccs &&
         e.lds_bytes == d.lds_bytes && e.l2_bytes == d.l2_bytes &&
         e.memory_clock_khz == d.memory_clock_khz && e.memory_bus_bits == d.memory_bus_bits &&
         e.engine_clock_khz == d.engine_clock_khz && e.se_per_xcc == d.se_per_xcc &&
         e.wgp_per_se == d.wgp_per_se && e.memory_partitions == d.memory_partitions &&
         e.llc_bytes == d.llc_bytes && m.context.cu_budget == c.cu_budget &&
         m.context.schedule == c.schedule &&
         m.context.uniform_summation_order == c.uniform_summation_order &&
         m.context.workspace_bytes == c.workspace_bytes;
}

#if TW_LEVER_MEMO_CHECK
// Whether `launch` plans the first config of every key of the remembered
// tier as it did for the remembered ranking, in every field of LaunchPlan
// (a field added to it stops the bindings from compiling until they name it;
// compare it here too).
bool same_plans(const Scratch& s,
                const LaunchModel& launch,
                const std::vector<Config>& configs,
                const PoolKeys& keys,
                const Problem& problem,
                const ExecutionContext& context) {
  for (std::size_t i = 0; i < s.tier1.size(); ++i) {
    const LaunchPlan now   = launch.plan(configs[keys.first[s.tier1[i]]], problem, context);
    const LaunchPlan& then = s.plans[i];
    [[maybe_unused]] const auto& [dynamic_queue, grid_wgs, partial_reduction] = then;
    if (now.dynamic_queue != then.dynamic_queue || now.grid_wgs != then.grid_wgs ||
        now.partial_reduction != then.partial_reduction)
      return false;
  }
  return true;
}
#endif

// What rank_in_cell writes for the remembered ranking (Scratch::memo), with
// no prior: its tier's keys with a finite score, ordered as rank_tier orders
// them, then the results.
void replay_memo(Scratch& s,
                 const Cell& cell,
                 const Problem& problem,
                 const std::vector<Config>& configs,
                 const PoolView& keys,
                 const Output& out) {
  const std::size_t n            = configs.size();
  const std::size_t nk           = keys.first.size();
  const std::uint32_t remembered = s.memo.epoch;
  const std::uint32_t epoch      = s.next_epoch(nk);
  ++s.memo.counts.replays;
  ScratchVector<float>& score        = s.score;
  ScratchVector<std::size_t>& order  = s.order;
  ScratchVector<std::size_t>& ranked = s.ranked;
  ScratchVector<std::size_t>& run    = s.run;
  order.clear();
  order.reserve(s.memo.survivor_configs);
  ranked.clear();
  for (const std::size_t key : s.tier1)
    if (s.scored[key] == remembered) {
      s.scored[key] = epoch;
      ranked.push_back(key);
    }
  const auto better = [&](std::size_t a, std::size_t b) {
    return score[a] > score[b] || (!(score[b] > score[a]) && a < b);
  };
  const std::size_t want = out.limit - order.size();
  std::size_t end        = ranked.size();
  if (want < end) {
    const auto mid = ranked.begin() + static_cast<std::ptrdiff_t>(want);
    std::partial_sort(ranked.begin(), mid, ranked.end(), better);
    const float last = score[*(mid - 1)];
    const auto tied =
        std::partition(mid, ranked.end(), [&](std::size_t key) { return score[key] == last; });
    std::sort(mid, tied);
    end = static_cast<std::size_t>(tied - ranked.begin());
  } else {
    std::sort(ranked.begin(), ranked.end(), better);
  }
  for (std::size_t i = 0; i < end && order.size() < out.limit;) {
    std::size_t j = i + 1;
    while (j < end && score[ranked[j]] == score[ranked[i]]) ++j;
    if (j == i + 1) {
      const std::size_t key = ranked[i];
      order.insert(order.end(),
                   keys.members.begin() + static_cast<std::ptrdiff_t>(keys.member_begin[key]),
                   keys.members.begin() + static_cast<std::ptrdiff_t>(keys.member_begin[key + 1]));
    } else {
      run.clear();
      for (std::size_t r = i; r < j; ++r)
        for (std::size_t m = keys.member_begin[ranked[r]]; m < keys.member_begin[ranked[r] + 1];
             ++m)
          run.push_back(keys.members[m]);
      std::sort(run.begin(), run.end());
      order.insert(order.end(), run.begin(), run.end());
    }
    i = j;
  }
  if (order.size() > out.limit) order.resize(out.limit);

  if (env_knobs().pick_log && !order.empty())
    log_pick(
        problem, cell, configs[order.front()], score[keys.key_of[order.front()]], order.front(), n);

  std::vector<Result>& results = out.results;
  results.clear();
  if (!out.unscored) {
    results.reserve(order.size());
    for (std::size_t ci : order)
      results.push_back(Result{ci, static_cast<double>(score[keys.key_of[ci]]), true});
    TILEWRIGHT_STAGE_END(Results);
    return;
  }
  results.resize(n);
  std::size_t pos = 0;
  for (std::size_t ci : order)
    results[pos++] = Result{ci, static_cast<double>(score[keys.key_of[ci]]), true};
  for (std::size_t j = 0; j < n; ++j)
    if (s.scored[keys.key_of[j]] != epoch) results[pos++] = Result{j, 0.0, false};
  TILEWRIGHT_STAGE_END(Results);
}
#endif

// `prior` orders equal scores when non-null. Without a source, `standins`
// holds the view-key hashes of the stand-ins that join the cell's whitelist
// on the pool (active_standins; null for none); a source's cell cache holds
// their keys after the cell's own. `envelope_cascade` is the cascade width on
// a device outside the model's device envelope (PoolOptions::
// envelope_cascade_keys); `hardware` is the served hardware.
void rank_in_cell(const Model& model,
                  std::size_t cell_index,
                  const Problem& problem,
                  const Hardware& hardware,
                  const ExecutionContext& context,
                  const std::vector<Config>& configs,
                  const PoolKeys& keys,
                  std::size_t min_scored,
                  const std::vector<double>* prior,
                  const CellCacheSource* source,
                  const LaunchModel* launch,
                  bool degraded,
                  const std::vector<std::uint64_t>* standins,
                  std::size_t envelope_cascade,
                  const Output& out) {
  // The pool's arrays and, below, the cell's whitelist and tensors as copied
  // into the source's HotArena once its prepare() has made one, else in place.
  const HotArena* arena =
      source != nullptr ? source->hot_arena.load(std::memory_order_acquire) : nullptr;
  if (arena != nullptr && arena->keys != &keys) arena = nullptr;
  std::optional<PoolView> own_pool;
  const PoolView& pool = arena != nullptr ? arena->pool : own_pool.emplace(keys);
#if TW_LEVER_MEMO
  const LaunchModel* const pool_launch = launch;
  {
    Scratch& sm      = scratch();
    Scratch::Memo& m = sm.memo;
    bool hit         = m.valid && source != nullptr && prior == nullptr && m.source == source &&
               m.serial == source->serial && m.model == &model && m.keys == &keys &&
               m.launch == launch && m.cell == cell_index && min_scored <= m.survivor_configs &&
               m.epoch == sm.epoch && sm.epoch < Scratch::kMaxEpoch &&
               same_ranking_inputs(m, problem, hardware, context);
    m.valid = false;
#if TW_LEVER_MEMO_CHECK
    if (hit && m.planned && !same_plans(sm, *launch, configs, keys, problem, context)) {
      ++m.counts.plan_changes;
      hit = false;
    }
#endif
    if (hit) return replay_memo(sm, model.cells[cell_index], problem, configs, pool, out);
  }
#endif
  const std::size_t n                              = configs.size();
  const std::size_t nk                             = keys.first.size();
  const FeatureCatalog& cat                        = *model.catalog;
  const std::size_t i_dim                          = model.item_dim;
  const Cell& cell                                 = model.cells[cell_index];
  const std::shared_ptr<const CellWeights> weights = model.weights(cell_index);
  std::shared_ptr<const CellCache> held =
      source != nullptr ? source->cache(cell_index, *weights, false) : nullptr;
  const CellCache* cache   = held.get();
  const HotCell* const hot = arena != nullptr ? &arena->cells[cell_index] : nullptr;
  std::optional<WeightsView> own_weights;
  const WeightsView& w = hot != nullptr ? hot->weights : own_weights.emplace(*weights);
  WhitelistView wl     = hot != nullptr     ? hot->whitelist
                         : cache != nullptr ? WhitelistView(*cache)
                                            : WhitelistView();
  const Kernels& k     = kernels();
  Scratch& s           = scratch();
  const auto size_of   = [&](std::size_t key) {
    return pool.member_begin[key + 1] - pool.member_begin[key];
  };

  std::uint32_t epoch = s.next_epoch(nk);
#if TW_LEVER_PREFETCH
  // A whitelist tier's ranking reads, per whitelisted key, lines scattered
  // over the pool's arrays and this thread's marks, then the query tower's
  // tensors in order: all are asked for here, before the first is needed.
  // The scoring's tensors are asked for during the query tower (below).
  if (cache != nullptr && has_whitelist(model, cell)) {
    for (const std::size_t key : wl.keys) {
      prefetch(&s.feasible[key]);
      prefetch(&s.in_tier1[key]);
      prefetch(&s.scored[key]);
      if (key < s.score.size()) prefetch(&s.score[key]);
      prefetch_object(&pool.shape[key], sizeof(KernelShape));
      prefetch(&wl.slot[key]);
      prefetch(&pool.first[key]);
    }
    prefetch_vector(w.q_mean);
    prefetch_vector(w.q_scale);
    prefetch_vector(w.q_lo);
    prefetch_vector(w.q_hi);
    prefetch_blocks(w.q_w0);
    prefetch_vector(w.q_b0);
    prefetch_blocks(w.q_w2);
    prefetch_vector(w.q_b2);
    prefetch_blocks(w.q_w4);
    prefetch_vector(w.q_b4);
  }
#endif
  Feasibility rules(
      problem, hardware, keys.nt_a, keys.nt_b, model.soft_rules, model.alignment_veto);
  const auto feasible = [&](std::size_t key) {
    std::uint32_t& f = s.feasible[key];
    if (f < 2 * epoch) f = 2 * epoch + (rules(pool.shape[key]) ? 1 : 0);
    return f == 2 * epoch + 1;
  };
  TILEWRIGHT_STAGE_LAP(Setup);

  const bool have_whitelist         = has_whitelist(model, cell);
  ScratchVector<std::size_t>& tier1 = s.tier1;
  tier1.clear();
  std::size_t tier1_configs = 0;
  // Of a whitelist tier 1, the configs of the cell's own whitelisted keys (the
  // survivors), without the stand-ins': tier 2 is built and counted from them.
  std::size_t survivor_configs = 0;
  const auto add_tier1         = [&](std::size_t key) {
    tier1.push_back(key);
    s.in_tier1[key] = epoch;
    tier1_configs += size_of(key);
  };
  // With a trained-key gate the untrained keys are candidates only when no
  // trained key is feasible (`all_keys`); the cell cache then holds trained
  // keys only.
  bool all_keys        = false;
  const auto candidate = [&](std::size_t key) {
    return all_keys || keys.trained.empty() || keys.trained[key] != 0;
  };
  const bool pruned     = cache != nullptr && cache->pruned;
  const bool plain_pass = pruned && rules.all_pass(cache->plain_bounds);
  const bool hinted     = pruned && cache->hinted_keys > 0 && rules.hinted_may_pass();
  // Where the rules other than the non-temporal one pass every key of a
  // kind, the non-temporal rule alone decides its keys.
  const bool plain_tile  = pruned && rules.all_but_non_temporal_pass(cache->plain_bounds);
  const bool hinted_tile = hinted && rules.all_but_non_temporal_pass(cache->hinted_bounds);
  ScratchVector<std::uint32_t>& passing = s.passing;
  std::size_t n_passing                 = 0;
  bool listed_passing                   = false;
  const auto plain_and_kept             = [&]() -> const std::vector<std::uint32_t>& {
    return cache->kept_hinted.empty() ? cache->plain : cache->plain_and_kept;
  };
  // Lists in `passing` the feasible keys of a pruned cell, ascending.
  const auto list_passing = [&] {
    if (plain_pass && rules.only_kept_hinted_may_pass()) {
      // The plain keys and the kept members the other rules pass, merged.
      const std::vector<std::uint32_t>& plain = cache->plain;
      if (passing.size() < plain.size() + cache->kept_hinted.size())
        passing.resize(plain.size() + cache->kept_hinted.size());
      std::size_t i = 0;
      for (const std::uint32_t key : cache->kept_hinted) {
        if (!hinted_tile && !feasible(key)) continue;
        for (; i < plain.size() && plain[i] < key; ++i) passing[n_passing++] = plain[i];
        passing[n_passing++] = key;
      }
      for (; i < plain.size(); ++i) passing[n_passing++] = plain[i];
      return;
    }
    const std::vector<std::uint32_t>& possible = cache->possible;
    if (passing.size() < possible.size()) passing.resize(possible.size());
    const std::vector<CellCache::Possible>& shape = cache->possible_shape;
    if (plain_tile && (hinted_tile || !hinted)) {
      // The outcome of the non-temporal rule and the alignment veto for each
      // value of their tests.
      unsigned char pass[64];
      for (unsigned t = 0; t < 64; ++t) {
        const bool r = !rules.vetoed(t >> 3) &&
                       rules.non_temporal_rule(t & 1, (t >> 1) & 1, (t >> 2) & 1, t >> 3);
        pass[t] = (t >> 3 == 0 ? plain_pass || r : hinted && r) ? 1 : 0;
      }
      if (!rules.family_region()) {
        for (std::size_t i = 0; i < possible.size(); ++i) {
          const CellCache::Possible& k = shape[i];
          const unsigned t             = (rules.tile_aligned(k.mt_k_low) ? 1u : 0u) |
                             (rules.b_branch(k.mt_m) ? 2u : 0u) |
                             (rules.a_branch(k.mt_n) ? 4u : 0u) | (unsigned{k.hints} << 3);
          passing[n_passing] = possible[i];
          n_passing += pass[t];
        }
      } else {
        // Whether a family's kept member passes, for each value of the rule's
        // tests and of the family's members (kFamilyPlain, NtA, NtB).
        unsigned char keep[64];
        rules.family_keep_table(keep);
        for (std::size_t i = 0; i < possible.size(); ++i) {
          const CellCache::Possible& k = shape[i];
          const unsigned tests         = (rules.tile_aligned(k.mt_k_low) ? 1u : 0u) |
                                 (rules.b_branch(k.mt_m) ? 2u : 0u) |
                                 (rules.a_branch(k.mt_n) ? 4u : 0u);
          const unsigned kept = (k.family & kFamilyFallback) != 0 ? 1u : 0u;
          passing[n_passing]  = possible[i];
          n_passing += pass[tests | (unsigned{k.hints} << 3)] |
                       (keep[tests | (unsigned{k.family & 7u} << 3)] & kept);
        }
      }
    } else {
      for (std::size_t i = 0; i < possible.size(); ++i) {
        const std::size_t key        = possible[i];
        const CellCache::Possible& k = shape[i];
        const auto rule              = [&] {
          return !rules.vetoed(k.hints) && rules.non_temporal_rule(rules.tile_aligned(k.mt_k_low),
                                                                   rules.b_branch(k.mt_m),
                                                                   rules.a_branch(k.mt_n),
                                                                   k.hints,
                                                                   k.family);
        };
        const bool ok      = k.hints == 0 ? plain_pass || (plain_tile ? rule() : feasible(key))
                                          : hinted && (hinted_tile ? rule() : feasible(key));
        passing[n_passing] = static_cast<std::uint32_t>(key);
        n_passing += ok ? 1 : 0;
      }
    }
  };
  // Calls `f` on every feasible candidate key, ascending.
  const auto each_feasible = [&](auto&& f) {
    if (!pruned || all_keys) {
      for (std::size_t key = 0; key < nk; ++key)
        if (candidate(key) && feasible(key)) f(key);
      return;
    }
    if (plain_pass && !hinted) {
      for (const std::uint32_t key : cache->plain) f(key);
      return;
    }
    if (!listed_passing) {
      list_passing();
      listed_passing = true;
    }
    for (std::size_t i = 0; i < n_passing; ++i) f(passing[i]);
  };
  const auto add_feasible = [&](std::size_t key) {
    tier1.push_back(key);
    tier1_configs += size_of(key);
  };
  bool tier1_is_whitelist = have_whitelist;
  // The cell's stand-ins join its whitelist only while it keeps a feasible
  // key of its own; without one the cell ranks as it would without them.
  const auto build_tier1 = [&] {
    survivor_configs = 0;
    if (have_whitelist) {
      if (cache != nullptr) {
        for (std::size_t i = 0; i < wl.n_shortlisted; ++i)
          if (feasible(wl.keys[i])) add_tier1(wl.keys[i]);
        survivor_configs = tier1_configs;
        if (!tier1.empty())
          for (std::size_t i = wl.n_shortlisted; i < wl.keys.size(); ++i)
            if (feasible(wl.keys[i])) add_tier1(wl.keys[i]);
      } else {
        for (std::size_t key = 0; key < nk; ++key)
          if (candidate(key) && feasible(key) &&
              whitelisted(model, cell, configs[keys.first[key]], keys.attributes(key)))
            add_tier1(key);
        survivor_configs = tier1_configs;
        if (!tier1.empty() && standins != nullptr && !standins->empty())
          for (std::size_t key = 0; key < nk; ++key)
            if (s.in_tier1[key] != epoch && candidate(key) && feasible(key) &&
                hash_listed(model, configs[keys.first[key]], keys.attributes(key), *standins))
              add_tier1(key);
      }
    }
    if (tier1.empty()) {
      tier1_is_whitelist = false;
      if (plain_pass && !hinted) {
        tier1.assign(cache->plain.begin(), cache->plain.end());
        tier1_configs = cache->plain_configs;
      } else if (plain_pass && hinted_tile && rules.only_kept_hinted_may_pass()) {
        tier1.assign(plain_and_kept().begin(), plain_and_kept().end());
        tier1_configs = cache->plain_configs + cache->kept_configs;
      } else {
        each_feasible(add_feasible);
      }
    }
    if (tier1.empty() && !keys.trained.empty()) {
      all_keys = true;
      each_feasible(add_feasible);
    }
  };
  build_tier1();
  // The alignment veto takes no part in a ranking it would leave without a
  // kernel: the tiers are built again without it, under a new epoch, so that
  // no mark of the vetoed attempt counts.
  if (tier1.empty() && rules.vetoes()) {
    rules.drop_veto();
    epoch              = s.next_epoch(nk);
    tier1_configs      = 0;
    all_keys           = false;
    listed_passing     = false;
    n_passing          = 0;
    tier1_is_whitelist = have_whitelist;
    build_tier1();
  }
  if (tier1.empty()) return write_unscored(n, out);

  ScratchVector<std::size_t>& tier2 = s.tier2;
  tier2.clear();
  // A cell the drift fallback serves degraded always builds tier 2 behind a
  // whitelist tier 1, and ranks both as one tier (`merged`). Tier 2 leaves the
  // stand-ins out (they are in tier 1) and is built and counted from the
  // survivors' configs alone, so that it scores every key it would without
  // them.
  const bool merged = degraded && tier1_is_whitelist;
  if (tier1_is_whitelist && (merged || min_scored > survivor_configs))
    each_feasible([&](std::size_t key) {
      if (s.in_tier1[key] != epoch) tier2.push_back(key);
    });
  TILEWRIGHT_STAGE_LAP(Feasibility);
  if (cache != nullptr && (!tier1_is_whitelist || !tier2.empty())) {
    held  = source->cache(cell_index, *weights, true);
    cache = held.get();
    if (hot == nullptr) wl = WhitelistView(*cache);
  }

  const HwView hw                 = hw_view(model, hardware, context);
  const float* x_kernel           = source != nullptr ? source->inter_kernel(problem, hw) : nullptr;
  // The cascade's width: wider on a device outside the device envelope when
  // the pool's options ask for it.
  const std::size_t cascade_width = hw.outside_envelope && envelope_cascade > model.cascade_keys &&
                                            model.cascade_keys != 0
                                        ? envelope_cascade
                                        : model.cascade_keys;
  const std::size_t e             = cell.embed_dim;
  ScratchVector<float>& q_feat    = s.q_feat;
  ScratchVector<float>& i_feat    = s.i_feat;
  ScratchVector<float>& x_feat    = s.x_feat;
  ScratchVector<float>& norm      = s.norm;
  ScratchVector<float>& q_emb     = s.q_emb;
  ScratchVector<float>& i_emb     = s.i_emb;
  ScratchVector<float>& h0        = s.h0;
  ScratchVector<float>& h2        = s.h2;
  ScratchVector<float>& x_problem = s.x_problem;
  q_feat.resize(cat.query_dim);
  i_feat.resize(i_dim);
  x_feat.resize(cat.inter_dim);
  norm.resize(std::max(cat.query_dim, std::max(i_dim, cat.inter_dim)));
  q_emb.resize(e);
  i_emb.resize(e);
  h0.resize(cell.hidden_dim);
  h2.resize(cell.hidden_dim);
#if TW_LEVER_PREFETCH
  // Whether rank_tier will plan the tier's keys: their launch records are
  // then asked for during the query tower as well (below).
  const bool prefetch_launch = tier1_is_whitelist && launch != nullptr && cat.reads_launch;
  // The configs and kernel features of the tier's keys, which only their
  // first-config indices locate, during the query tower.
  if (tier1_is_whitelist) {
    for (const std::size_t key : tier1) {
      prefetch_object(&configs[pool.first[key]], sizeof(Config));
      // The line of its index, which locates its launch record (a Config
      // may span three lines).
      if (prefetch_launch) prefetch(&configs[pool.first[key]].index);
      if (x_kernel != nullptr)
        prefetch_object(x_kernel + key * cat.inter_kernel_dim,
                        cat.inter_kernel_dim * sizeof(float));
    }
    // The scoring's tensors, during the query tower.
    prefetch_vector(w.x_mean);
    prefetch_vector(w.x_scale);
    prefetch_vector(w.x_lo);
    prefetch_vector(w.x_hi);
    prefetch_vector(w.x_w0);
    prefetch_vector(w.x_b0);
    prefetch_vector(w.x_w2);
    if (cache != nullptr) prefetch_vector(wl.emb);
    prefetch_vector(s.x_batch);
    prefetch_vector(s.h_batch);
  }
#endif
  TILEWRIGHT_STAGE_LAP(Setup);
  cat.query(problem, hw, q_feat.data());
  if (x_kernel != nullptr) {
    x_problem.resize(cat.inter_problem_dim);
    cat.inter_problem(problem, hw, x_problem.data());
  }
#if TW_LEVER_PREFETCH
  // The tier's launch records (LaunchModel::prefetch), which the configs'
  // indices locate, once those (asked for above) have had the query
  // features' time to arrive: the records arrive during the query embedding,
  // before rank_tier plans the tier.
  if (prefetch_launch)
    for (const std::size_t key : tier1) launch->prefetch(configs[pool.first[key]]);
#endif
  query_embedding(
      k, cell, w, q_feat.data(), cat.query_dim, norm.data(), h0.data(), h2.data(), q_emb.data());
  TILEWRIGHT_STAGE_LAP(QueryTower);

  // A cascade model scores a tier that is not a whitelist by the embedding
  // term alone and keeps its best `cascade_keys` candidates, and more while
  // the tiers so far (`before` configs ahead of this one) keep fewer than
  // `min_scored` configs, for the full score. Candidates are keys, or views
  // when launch keys split them: keys of one view share the embedding term,
  // and other_emb has a row per view. `configs_of` counts a candidate's
  // configs, `item_key` names a key whose item features it has. The
  // candidates are ascending; so is what is kept. Returns the configs kept;
  // sets `scored` when s.emb holds the embedding term of every candidate
  // kept, or -inf where it is not finite.
  ScratchVector<float>& emb = s.emb;
  bool scored               = false;
  const auto cascade_by     = [&](ScratchVector<std::size_t>& candidates,
                              std::size_t tier_configs,
                              std::size_t before,
                              const auto& configs_of,
                              const auto& item_key) {
    const std::size_t width = cascade_width;
    // Every candidate would be kept.
    if (width == 0 || candidates.size() <= width || before + tier_configs <= min_scored)
      return tier_configs;
    scored = true;
    if (emb.size() < nk) emb.resize(nk);
    const auto better = [&](std::size_t a, std::size_t b) {
      return emb[a] > emb[b] || (!(emb[b] > emb[a]) && a < b);
    };
    if (cache != nullptr) {
      // Candidates of a tier that is not a whitelist are outside the cell's
      // own whitelist (stand-ins may be among them), so other_emb holds their
      // rows.
      // Every block of 16 rows that holds a candidate, at once; the
      // candidates are ascending.
      const std::size_t views = keys.views();
      float raw[16]           = {};
      std::size_t block       = views;
      if (!rules.family_region() || cache->kept_row.empty()) {
        for (const std::size_t c : candidates) {
          if (c / 16 != block) {
            block = c / 16;
            const BlockWeights rows{
                BlockWeights::Type::F32, &cache->other_emb[block * 16 * e], 1.0f};
            k.linear_blocks(
                rows, nullptr, q_emb.data(), std::min<std::size_t>(16, views - block * 16), e, raw);
          }
          const float v = raw[c % 16] / w.temperature;
          emb[c]        = finite(v) ? v : -std::numeric_limits<float>::infinity();
        }
      } else {
        float kept_raw[16]     = {};
        std::size_t kept_block = cache->kept_views;
        for (const std::size_t c : candidates) {
          const std::uint32_t r = cache->kept_row[c];
          float raw_c           = 0.0f;
          if (r == kNoSlot) {
            if (c / 16 != block) {
              block = c / 16;
              const BlockWeights rows{
                  BlockWeights::Type::F32, &cache->other_emb[block * 16 * e], 1.0f};
              k.linear_blocks(rows,
                              nullptr,
                              q_emb.data(),
                              std::min<std::size_t>(16, views - block * 16),
                              e,
                              raw);
            }
            raw_c = raw[c % 16];
          } else {
            if (r / 16 != kept_block) {
              kept_block = r / 16;
              const BlockWeights rows{
                  BlockWeights::Type::F32, &cache->kept_emb[kept_block * 16 * e], 1.0f};
              k.linear_blocks(rows,
                              nullptr,
                              q_emb.data(),
                              std::min<std::size_t>(16, cache->kept_views - kept_block * 16),
                              e,
                              kept_raw);
            }
            raw_c = kept_raw[r % 16];
          }
          const float v = raw_c / w.temperature;
          emb[c]        = finite(v) ? v : -std::numeric_limits<float>::infinity();
        }
      }
    } else {
      for (std::size_t c : candidates) {
        const std::size_t key = item_key(c);
        cat.item(model, configs[keys.first[key]], keys.attributes(key), i_feat.data());
        item_embedding(
            k, cell, *weights, i_feat.data(), i_dim, norm.data(), h0.data(), i_emb.data());
        const float v = k.dot(q_emb.data(), i_emb.data(), e) / w.temperature;
        emb[c]        = finite(v) ? v : -std::numeric_limits<float>::infinity();
      }
    }
    TILEWRIGHT_STAGE_LAP(Stage1);
    // Every candidate has a config, so the best `width` hold at least `width`
    // configs.
    if (before + width >= min_scored && nk <= 0xFFFFFFFFull) {
      ScratchVector<std::uint64_t>& ordered = s.ordered;
      ordered.resize(candidates.size());
      for (std::size_t i = 0; i < candidates.size(); ++i)
        ordered[i] = order_key(emb[candidates[i]], candidates[i]);
      s.spare.resize(ordered.size());
      select_largest(ordered.data(), ordered.size(), width, s.spare.data());
      candidates.resize(width);
      for (std::size_t i = 0; i < width; ++i) candidates[i] = order_key_index(ordered[i]);
      std::sort(candidates.begin(), candidates.end());
      std::size_t kept = 0;
      for (const std::size_t c : candidates) kept += configs_of(c);
      TILEWRIGHT_STAGE_LAP(TopW);
      return kept;
    }
    std::size_t keep = width;
    std::nth_element(candidates.begin(),
                     candidates.begin() + static_cast<std::ptrdiff_t>(keep - 1),
                     candidates.end(),
                     better);
    std::size_t kept = 0;
    for (std::size_t i = 0; i < keep; ++i) kept += configs_of(candidates[i]);
    if (before + kept < min_scored) {
      std::sort(candidates.begin() + static_cast<std::ptrdiff_t>(keep), candidates.end(), better);
      while (keep < candidates.size() && before + kept < min_scored)
        kept += configs_of(candidates[keep++]);
    }
    candidates.resize(keep);
    std::sort(candidates.begin(), candidates.end());
    TILEWRIGHT_STAGE_LAP(TopW);
    return kept;
  };
  // With launch keys, a tier's views are listed once each (a whitelist admits
  // or rejects a view as a whole, so a view's feasible keys are all in one
  // tier) and a kept view brings all its feasible keys.
  const bool split = keys.views() != nk;
  const auto split_cascade =
      [&](ScratchVector<std::size_t>& tier, std::size_t tier_configs, std::size_t before) {
        const std::size_t width = cascade_width;
        if (width == 0 || tier.size() <= width || before + tier_configs <= min_scored)
          return tier_configs;
        if (s.listed.size() < nk) s.listed.resize(nk, 0);
        ScratchVector<std::size_t>& views = s.views;
        views.clear();
        for (std::size_t key : tier) {
          std::uint32_t& mark = s.listed[keys.view_of[key]];
          if (mark != epoch) {
            mark = epoch;
            views.push_back(keys.view_of[key]);
          }
        }
        if (views.size() <= width) return tier_configs;
        const auto view_configs = [&](std::size_t v) {
          std::size_t c = 0;
          for (std::size_t i = keys.view_begin[v]; i < keys.view_begin[v + 1]; ++i)
            if (feasible(keys.view_keys[i])) c += size_of(keys.view_keys[i]);
          return c;
        };
        const std::size_t kept =
            cascade_by(views, tier_configs, before, view_configs, [&](std::size_t v) {
              return keys.first_of_view(v);
            });
        tier.clear();
        for (std::size_t v : views)
          for (std::size_t i = keys.view_begin[v]; i < keys.view_begin[v + 1]; ++i)
            if (feasible(keys.view_keys[i])) tier.push_back(keys.view_keys[i]);
        std::sort(tier.begin(), tier.end());
        return kept;
      };
  const auto by_key = [](std::size_t key) { return key; };
  if (!tier1_is_whitelist)
    tier1_configs = split ? split_cascade(tier1, tier1_configs, 0)
                          : cascade_by(tier1, tier1_configs, 0, size_of, by_key);
  // MLREC_v2 models score every key of tier 2, which follows a whitelist tier
  // 1 and counts its survivors' configs before it.
  if (!tier2.empty() && model.format_version >= 3) {
    std::size_t tier2_configs = 0;
    for (std::size_t key : tier2) tier2_configs += size_of(key);
    if (split)
      split_cascade(tier2, tier2_configs, survivor_configs);
    else
      cascade_by(tier2, tier2_configs, survivor_configs, size_of, by_key);
  }

  // Read only for keys scored by this call.
  ScratchVector<float>& score = s.score;
  if (score.size() < nk) score.resize(nk);
  ScratchVector<std::size_t>& order  = s.order;
  ScratchVector<std::size_t>& ranked = s.ranked;
  ScratchVector<std::size_t>& run    = s.run;
  order.clear();
  order.reserve(tier1_configs);
  // Interaction scores of up to kBatch keys at a time: column c of x_batch
  // holds the interaction features of key c of the batch. A batch costs about
  // as much as kMinBatch keys scored one at a time.
  constexpr std::size_t kMinBatch = 6;
  BatchBuffer& x_batch            = s.x_batch;
  BatchBuffer& h_batch            = s.h_batch;
  x_batch.resize(cat.inter_dim * kBatch);
  h_batch.resize(cell.inter_hidden * kBatch);
  if (!cat.reads_launch) launch = nullptr;
  // At most one tier went through the cascade; the keys of `tier` from
  // position `reuse_from` on are that tier's, whose embedding terms the
  // cascade computed. A non-finite embedding term makes the total non-finite
  // either way, so the cascade's -inf stands for it.
  const auto rank_tier = [&](const ScratchVector<std::size_t>& tier, std::size_t reuse_from) {
    ranked.clear();
    // The keys' scattered data is requested at once rather than as each key
    // is scored, and their plans asked for before any is scored.
    for (const std::size_t key : tier) {
      prefetch(&pool.first[key]);
      if (x_kernel != nullptr) prefetch(x_kernel + key * cat.inter_kernel_dim);
    }
    for (const std::size_t key : tier) prefetch(&configs[pool.first[key]]);
    ScratchVector<LaunchPlan>& plans = s.plans;
    plans.assign(tier.size(), LaunchPlan{});
    if (launch != nullptr)
      for (std::size_t i = 0; i < tier.size(); ++i)
        plans[i] = launch->plan(configs[pool.first[tier[i]]], problem, context);
    TILEWRIGHT_STAGE_LAP(Launch);
    float emb_score[kBatch], inter[kBatch];
    for (std::size_t b0 = 0; b0 < tier.size(); b0 += kBatch) {
      const std::size_t nc = std::min(kBatch, tier.size() - b0);
      const bool batched   = nc >= kMinBatch;
      for (std::size_t c = 0; c < nc; ++c) {
        const std::size_t key = tier[b0 + c];
        const Config& cfg     = configs[pool.first[key]];
        const std::int64_t* a = pool.attributes(key);
        if (b0 + c >= reuse_from) {
          emb_score[c] = emb[keys.view(key)];
        } else {
          const float* ie = nullptr;
          if (cache != nullptr) {
            ie = cached_embedding(wl, *cache, keys, key, e, i_emb.data());
          } else {
            cat.item(model, cfg, a, i_feat.data());
            item_embedding(
                k, cell, *weights, i_feat.data(), i_dim, norm.data(), h0.data(), i_emb.data());
            ie = i_emb.data();
          }
          emb_score[c] = k.dot(q_emb.data(), ie, e) / w.temperature;
        }
        TILEWRIGHT_STAGE_LAP(FullScore);
        const LaunchPlan& plan = plans[b0 + c];
        if (x_kernel != nullptr)
          cat.inter_pair(problem,
                         cfg,
                         a,
                         model,
                         hw,
                         x_kernel + key * cat.inter_kernel_dim,
                         x_problem.data(),
                         plan,
                         x_feat.data());
        else
          cat.inter(model, problem, cfg, a, hw, plan, x_feat.data());
        TILEWRIGHT_STAGE_LAP(InterFeatures);
        if (batched) {
          for (std::size_t j = 0; j < cat.inter_dim; ++j) x_batch[j * kBatch + c] = x_feat[j];
        } else {
          whiten(x_feat.data(), w.x_mean, w.x_scale, w.x_lo, w.x_hi, cat.inter_dim, norm.data());
          k.linear_relu(w.x_w0.data(),
                        w.x_b0.data(),
                        norm.data(),
                        cell.inter_hidden,
                        cat.inter_dim,
                        h_batch.data());
          inter[c] = k.dot(w.x_w2.data(), h_batch.data(), cell.inter_hidden);
        }
      }
      if (batched) {
        for (std::size_t j = 0; j < cat.inter_dim; ++j)
          std::fill(&x_batch[j * kBatch] + nc, &x_batch[j * kBatch] + kBatch, 0.0f);
        k.whiten_batch(x_batch.data(),
                       w.x_mean.data(),
                       w.x_scale.data(),
                       w.x_lo.empty() ? nullptr : w.x_lo.data(),
                       w.x_hi.data(),
                       cat.inter_dim);
        k.interaction_batch(w.x_w0.data(),
                            w.x_b0.data(),
                            w.x_w2.data(),
                            x_batch.data(),
                            cell.inter_hidden,
                            cat.inter_dim,
                            nc,
                            h_batch.data(),
                            inter);
      }
      for (std::size_t c = 0; c < nc; ++c) {
        const float total = emb_score[c] + (w.x_b2 + inter[c]);
        if (!finite(total)) continue;
        const std::size_t key = tier[b0 + c];
        score[key]            = total;
        s.scored[key]         = epoch;
        ranked.push_back(key);
      }
    }
    TILEWRIGHT_STAGE_LAP(FullScore);
    const auto better = [&](std::size_t a, std::size_t b) {
      return score[a] > score[b] || (!(score[b] > score[a]) && a < b);
    };
    // Every key has a config, so the best `want` keys, with the keys tied with
    // the last of them, hold the first `want` configs of the tier.
    const std::size_t want = out.limit - order.size();
    std::size_t end        = ranked.size();
    if (want < end) {
      const auto mid = ranked.begin() + static_cast<std::ptrdiff_t>(want);
      std::partial_sort(ranked.begin(), mid, ranked.end(), better);
      const float last = score[*(mid - 1)];
      const auto tied =
          std::partition(mid, ranked.end(), [&](std::size_t key) { return score[key] == last; });
      std::sort(mid, tied);
      end = static_cast<std::size_t>(tied - ranked.begin());
    } else {
      std::sort(ranked.begin(), ranked.end(), better);
    }
    // Configs whose keys score equally interleave in input (or prior) order.
    for (std::size_t i = 0; i < end && order.size() < out.limit;) {
      std::size_t j = i + 1;
      while (j < end && score[ranked[j]] == score[ranked[i]]) ++j;
      if (j == i + 1 && prior == nullptr) {
        const std::size_t key = ranked[i];
        order.insert(
            order.end(),
            pool.members.begin() + static_cast<std::ptrdiff_t>(pool.member_begin[key]),
            pool.members.begin() + static_cast<std::ptrdiff_t>(pool.member_begin[key + 1]));
      } else {
        run.clear();
        for (std::size_t r = i; r < j; ++r)
          for (std::size_t m = pool.member_begin[ranked[r]]; m < pool.member_begin[ranked[r] + 1];
               ++m)
            run.push_back(pool.members[m]);
        if (j > i + 1) std::sort(run.begin(), run.end());
        if (prior != nullptr)
          std::stable_sort(run.begin(), run.end(), [&](std::size_t a, std::size_t b) {
            return prior_before((*prior)[a], (*prior)[b]);
          });
        order.insert(order.end(), run.begin(), run.end());
      }
      i = j;
    }
    TILEWRIGHT_STAGE_LAP(Results);
  };
  const std::size_t whitelist_keys = tier1.size();
  if (merged) tier1.insert(tier1.end(), tier2.begin(), tier2.end());
  rank_tier(tier1,
            scored && !tier1_is_whitelist ? 0
            : scored && merged            ? whitelist_keys
                                          : tier1.size());
#if TW_LEVER_MEMO
  if (source != nullptr && prior == nullptr && tier1_is_whitelist && tier2.empty() && !degraded) {
    Scratch::Memo& m   = s.memo;
    m.valid            = true;
    m.source           = source;
    m.serial           = source->serial;
    m.model            = &model;
    m.keys             = &keys;
    m.launch           = pool_launch;
    m.planned          = launch != nullptr;
    m.cell             = cell_index;
    m.survivor_configs = survivor_configs;
    m.epoch            = epoch;
    m.problem          = problem;
    m.hardware         = hardware;
    m.context          = context;
  }
#endif
  if (!merged && !tier2.empty() && order.size() < out.limit)
    rank_tier(tier2, scored && tier1_is_whitelist ? 0 : tier2.size());
  if (order.size() > out.limit) order.resize(out.limit);

  if (env_knobs().pick_log && !order.empty())
    log_pick(
        problem, cell, configs[order.front()], score[pool.key_of[order.front()]], order.front(), n);

  std::vector<Result>& results = out.results;
  results.clear();
  if (!out.unscored) {
    results.reserve(order.size());
    for (std::size_t ci : order)
      results.push_back(Result{ci, static_cast<double>(score[pool.key_of[ci]]), true});
    TILEWRIGHT_STAGE_END(Results);
    return;
  }
  // Every member of a scored key is in `order`.
  results.resize(n);
  std::size_t pos = 0;
  for (std::size_t ci : order)
    results[pos++] = Result{ci, static_cast<double>(score[pool.key_of[ci]]), true};
  for (std::size_t j = 0; j < n; ++j)
    if (s.scored[pool.key_of[j]] != epoch) results[pos++] = Result{j, 0.0, false};
  TILEWRIGHT_STAGE_END(Results);
}

// `keys` null: built from `configs`. `envelope_cascade` as rank_in_cell.
void rank_pool(const Model& model,
               const Problem& problem,
               const Hardware& given,
               const ExecutionContext& context,
               const std::vector<Config>& configs,
               const PoolKeys* keys,
               std::size_t min_scored,
               TieBreak tie_break,
               const std::vector<double>* prior,
               const CellCacheSource* source,
               const LaunchModel* launch,
               std::size_t envelope_cascade,
               const Output& out) {
  TILEWRIGHT_STAGE_BEGIN();
  const std::size_t n = configs.size();
  if (prior != nullptr && prior->size() != n)
    throw std::invalid_argument("tilewright: the prior holds " + std::to_string(prior->size()) +
                                " values for " + std::to_string(n) + " configs");
  if (n == 0 || (out.limit == 0 && !out.unscored)) return out.results.clear();
  const Hardware hardware = served_hardware(model, given);
  // Features and launch plans are those of the context the model scores
  // `context` at; the caller launches the kernels with its own budget.
  const std::optional<ExecutionContext> scoring =
      model.catalog->scoring_context(model, context, hardware);
  if (!scoring || !valid_hardware(hardware)) return write_unscored(n, out);
  const int cell = route_cell(model, problem);
  if (cell < 0) return write_unscored(n, out);
  const std::vector<double>* order_prior = tie_break == TieBreak::Prior ? prior : nullptr;
  const std::size_t ci                   = static_cast<std::size_t>(cell);
  // A candidate set fixed its cells' bits and stand-ins when it was built; any
  // other pool gets the routed cell's from the same functions.
  std::vector<std::uint64_t> hashes, standins;
  bool hashed        = false;
  const auto pool_of = [&](const PoolKeys& k) -> const std::vector<std::uint64_t>& {
    if (!hashed) hashes = pool_view_hashes(model, configs, k);
    hashed = true;
    return hashes;
  };
  const auto degraded = [&](const PoolKeys& k) {
    if (model.drift_keep_ppm == 0) return false;
    if (source != nullptr) return !source->drift.empty() && source->drift[ci] != 0;
    return drift_degraded(model, model.cells[ci], pool_of(k));
  };
  const auto stand_ins = [&](const PoolKeys& k) -> const std::vector<std::uint64_t>* {
    if (model.standins.empty() || source != nullptr) return nullptr;
    standins = active_standins(model, ci, pool_of(k));
    return &standins;
  };
  if (keys != nullptr) {
    const bool is_degraded = degraded(*keys);
    return rank_in_cell(model,
                        ci,
                        problem,
                        hardware,
                        *scoring,
                        configs,
                        *keys,
                        min_scored,
                        order_prior,
                        source,
                        launch,
                        is_degraded,
                        stand_ins(*keys),
                        envelope_cascade,
                        out);
  }
  const PoolKeys built   = pool_keys(model, configs, launch);
  const bool is_degraded = degraded(built);
  rank_in_cell(model,
               ci,
               problem,
               hardware,
               *scoring,
               configs,
               built,
               min_scored,
               order_prior,
               source,
               launch,
               is_degraded,
               stand_ins(built),
               envelope_cascade,
               out);
}

std::vector<Result> rank_all(const Model& model,
                             const Problem& problem,
                             const Hardware& hardware,
                             const ExecutionContext& context,
                             const std::vector<Config>& configs,
                             const PoolKeys* keys,
                             std::size_t min_scored,
                             TieBreak tie_break,
                             const std::vector<double>* prior,
                             const CellCacheSource* source,
                             const LaunchModel* launch,
                             std::size_t envelope_cascade = 0) {
  std::vector<Result> results;
  rank_pool(model,
            problem,
            hardware,
            context,
            configs,
            keys,
            min_scored,
            tie_break,
            prior,
            source,
            launch,
            envelope_cascade,
            Output{results, std::numeric_limits<std::size_t>::max(), true});
  return results;
}

// rank_all of the configs whose clusters `hardware` fits
// (DeviceDescriptor::wgp_per_se), as results of every config of `configs`.
std::vector<Result> rank_fitting(const Model& model,
                                 const Problem& problem,
                                 const Hardware& hardware,
                                 const ExecutionContext& context,
                                 const std::vector<Config>& configs,
                                 std::size_t min_scored,
                                 TieBreak tie_break,
                                 const std::vector<double>* prior,
                                 const LaunchModel* launch,
                                 std::size_t envelope_cascade) {
  const std::size_t wgp_per_se = hardware.device.wgp_per_se;
  if (wgp_per_se != 0) {
    std::vector<std::size_t> cluster;
    cluster.reserve(configs.size());
    std::size_t most = 1;
    for (const Config& c : configs) {
      cluster.push_back(cluster_workgroups(c));
      most = std::max(most, cluster.back());
    }
    if (most > wgp_per_se) {
      const std::vector<std::size_t> position = fitting_positions(cluster, wgp_per_se);
      std::vector<Config> fit;
      fit.reserve(position.size());
      for (const std::size_t p : position) fit.push_back(configs[p]);
      std::vector<double> storage;
      std::vector<Result> results =
          rank_all(model,
                   problem,
                   hardware,
                   context,
                   fit,
                   nullptr,
                   min_scored,
                   tie_break,
                   fitting_prior(prior, position, configs.size(), storage),
                   nullptr,
                   launch,
                   envelope_cascade);
      widen_results(results, position, configs.size(), true);
      return results;
    }
  }
  return rank_all(model,
                  problem,
                  hardware,
                  context,
                  configs,
                  nullptr,
                  min_scored,
                  tie_break,
                  prior,
                  nullptr,
                  launch,
                  envelope_cascade);
}

}  // namespace

void set_rank_epoch(std::uint32_t epoch) noexcept {
  Scratch& s = scratch();
  for (ScratchVector<std::uint32_t>* v : {&s.feasible, &s.in_tier1, &s.scored, &s.listed})
    std::fill(v->begin(), v->end(), 0u);
  s.epoch = std::min(epoch, Scratch::kMaxEpoch);
#if TW_LEVER_MEMO
  s.memo.valid = false;
#endif
}

#if TW_LEVER_MEMO
MemoCounts memo_counts() noexcept { return scratch().memo.counts; }
#endif

void check_launch(const Model& model, const LaunchModel* launch) {
  const std::string& want = model.provenance.launch_model;
  if (want.empty()) return;
  if (launch == nullptr)
    throw std::invalid_argument("tilewright: the model was trained with launch model '" + want +
                                "' and the candidate set has none");
  const std::string got = launch->id();
  if (got != want)
    throw std::invalid_argument("tilewright: the model was trained with launch model '" + want +
                                "' and the candidate set's launch model is '" + got + "'");
}

int route_cell(const Model& model, const Problem& problem) noexcept {
  const long long forced = env_knobs().force_cell;
  if (forced >= 0 && static_cast<unsigned long long>(forced) < model.cells.size())
    return static_cast<int>(forced);
  return resolve_cell(model, problem);
}

std::vector<CellBounds> cell_bounds(const Model& model) {
  std::vector<CellBounds> bounds(model.cells.size());
  for (std::size_t base = 0; base < kBaseCells; ++base) {
    const Box box = base_box(base);
    if (walk_bounds(model, model.base_nodes[base], box, 0, bounds) || model.format_version < 3)
      continue;
    // Problems the base's own tree leaves without a cell go to the fallbacks
    // in order; every fallback up to the first that serves the whole box may
    // receive some.
    for (std::uint8_t other : model.base_fallbacks[base])
      if (walk_bounds(model, model.base_nodes[other], box, 0, bounds)) break;
  }
  return bounds;
}

PoolKeys pool_keys(const Model& model,
                   const std::vector<Config>& configs,
                   const LaunchModel* launch) {
  const FeatureCatalog& catalog = *model.catalog;
  const std::size_t n           = configs.size();
  if (!catalog.reads_launch || !model.launch_keys) launch = nullptr;
  // The launch key follows the view key in the grouping key only: whitelist
  // hashes cover the view key alone.
  const std::size_t size   = model.view_key_size + (launch != nullptr ? 1 : 0);
  const std::size_t n_attr = model.attribute_reads.size();
  PoolKeys p;
  p.attribute_count = n_attr;
  p.key_of.resize(n);
  p.first.reserve(n);
  std::vector<std::uint64_t> key_hash, first_launch, view_hash;
  std::vector<std::size_t> view_first;
  key_hash.reserve(n);
  std::uint64_t buffers[2][kMaxViewKeySize + 1], other[kMaxViewKeySize + 1];
  std::int64_t attrs[kMaxAttributeReads];
  std::size_t slots = 16;
  while (slots < 2 * n) slots <<= 1;
  const std::size_t empty = static_cast<std::size_t>(-1);
  std::vector<std::size_t> table(slots, empty), view_table;
  if (launch != nullptr) view_table.assign(slots, empty);
  const auto add_view = [&](const std::uint64_t* value, std::size_t key) {
    const std::uint64_t h = hash_key(value, model.view_key_size);
    for (std::size_t s = static_cast<std::size_t>(h) & (slots - 1);; s = (s + 1) & (slots - 1)) {
      const std::size_t v = view_table[s];
      if (v == empty) {
        view_table[s] = view_first.size();
        p.view_of.push_back(view_first.size());
        view_first.push_back(key);
        view_hash.push_back(h);
        return;
      }
      if (view_hash[v] != h) continue;
      const std::size_t vk = view_first[v];
      catalog.view_key(model, configs[p.first[vk]], p.attributes(vk), other);
      if (std::equal(value, value + model.view_key_size, other)) {
        p.view_of.push_back(v);
        return;
      }
    }
  };
  for (std::size_t ci = 0; ci < n; ++ci) {
    const Config& c = configs[ci];
    p.nt_a |= c.cache_hints_a == 4;
    p.nt_b |= c.cache_hints_b == 4;
    std::uint64_t* value = buffers[ci & 1];
    read_attributes(model, c, attrs);
    catalog.view_key(model, c, attrs, value);
    if (launch != nullptr) value[model.view_key_size] = launch->launch_key(c);
    if (ci > 0 && std::equal(value, value + size, buffers[(ci & 1) ^ 1])) {
      p.key_of[ci] = p.key_of[ci - 1];
      continue;
    }
    const std::uint64_t h = hash_key(value, size);
    for (std::size_t s = static_cast<std::size_t>(h) & (slots - 1);; s = (s + 1) & (slots - 1)) {
      const std::size_t key = table[s];
      if (key == empty) {
        table[s]     = p.first.size();
        p.key_of[ci] = p.first.size();
        p.first.push_back(ci);
        p.shape.push_back(kernel_shape(c));
        p.attribute_values.insert(p.attribute_values.end(), attrs, attrs + n_attr);
        key_hash.push_back(h);
        if (model.trained_key_gate) {
          const bool trained = std::binary_search(model.trained_keys.begin(),
                                                  model.trained_keys.end(),
                                                  view_key_hash(value, model.view_key_size));
          p.trained.push_back(trained ? 1 : 0);
          p.untrained += trained ? 0 : 1;
        }
        if (launch != nullptr) {
          first_launch.push_back(value[model.view_key_size]);
          add_view(value, p.first.size() - 1);
        }
        break;
      }
      if (key_hash[key] != h) continue;
      catalog.view_key(model, configs[p.first[key]], p.attributes(key), other);
      if (launch != nullptr) other[model.view_key_size] = first_launch[key];
      if (std::equal(value, value + size, other)) {
        p.key_of[ci] = key;
        break;
      }
    }
  }
  const std::size_t nk = p.first.size();
  // A gate that keeps every key changes nothing.
  if (p.untrained == 0) p.trained.clear();
  if (model.soft_rules.non_temporal && model.soft_rules.non_temporal_family) {
    const std::vector<std::uint8_t> family = family_bits(configs);
    for (std::size_t key = 0; key < nk; ++key) p.shape[key].family = family[p.first[key]];
  }
  if (view_first.size() == nk) {
    p.view_of.clear();
  } else if (!p.view_of.empty()) {
    const std::size_t nv = view_first.size();
    p.view_begin.assign(nv + 1, 0);
    p.view_keys.resize(nk);
    for (std::size_t key = 0; key < nk; ++key) ++p.view_begin[p.view_of[key] + 1];
    for (std::size_t v = 0; v < nv; ++v) p.view_begin[v + 1] += p.view_begin[v];
    std::vector<std::size_t> next(p.view_begin.begin(), p.view_begin.end() - 1);
    for (std::size_t key = 0; key < nk; ++key) p.view_keys[next[p.view_of[key]]++] = key;
  }
  p.member_begin.resize(nk + 1);
  p.members.resize(n);
  if (nk == n) {
    for (std::size_t ci = 0; ci <= n; ++ci) p.member_begin[ci] = ci;
    p.members = p.first;
    return p;
  }
  for (std::size_t ci = 0; ci < n; ++ci) ++p.member_begin[p.key_of[ci] + 1];
  for (std::size_t key = 0; key < nk; ++key) p.member_begin[key + 1] += p.member_begin[key];
  std::vector<std::size_t> next(p.member_begin.begin(), p.member_begin.end() - 1);
  for (std::size_t ci = 0; ci < n; ++ci) p.members[next[p.key_of[ci]]++] = ci;
  return p;
}

std::vector<Result> rank_keys(const Model& model,
                              const Problem& problem,
                              const Hardware& hardware,
                              const ExecutionContext& context,
                              const std::vector<Config>& configs,
                              const PoolKeys& keys,
                              std::size_t min_scored,
                              TieBreak tie_break,
                              const std::vector<double>* prior,
                              const LaunchModel* launch) {
  return rank_all(model,
                  problem,
                  hardware,
                  context,
                  configs,
                  &keys,
                  min_scored,
                  tie_break,
                  prior,
                  nullptr,
                  launch);
}

}  // namespace detail

#if defined(__linux__)
namespace {

constexpr std::size_t kHugePage = std::size_t{1} << 21;

#if defined(MADV_COLLAPSE)
constexpr int kMadvCollapse = MADV_COLLAPSE;
#else
constexpr int kMadvCollapse = 25;  // Linux 6.1 and later
#endif

// Whole huge pages for `bytes`, at least one.
std::size_t huge_length(std::size_t bytes) {
  return bytes <= kHugePage ? kHugePage : (bytes + kHugePage - 1) / kHugePage * kHugePage;
}

// Whether the system has transparent huge pages off ("never").
bool huge_pages_off() {
  static const bool off = [] {
    std::FILE* f = std::fopen("/sys/kernel/mm/transparent_hugepage/enabled", "r");
    if (f == nullptr) return false;
    char line[128]  = {};
    const bool read = std::fgets(line, sizeof line, f) != nullptr;
    std::fclose(f);
    return read && std::strstr(line, "[never]") != nullptr;
  }();
  return off;
}

}  // namespace
#endif

namespace detail {

// Heap memory starts kHeapOffset bytes past a kHeapAlign boundary: 64-byte
// aligned, and never at a 2 MiB boundary, where every mapping starts.
constexpr std::size_t kHeapOffset = 64;
constexpr std::align_val_t kHeapAlign{128};
// free_huge_pages tells heap memory from a mapping by its address alone.
static_assert(kHeapOffset % 64 == 0 && kHeapOffset > 0 &&
                  kHeapOffset < static_cast<std::size_t>(kHeapAlign) &&
                  (std::size_t{1} << 21) % static_cast<std::size_t>(kHeapAlign) == 0,
              "heap memory must start 64-byte aligned and never at a 2 MiB boundary");

namespace {
std::atomic<bool> refused_mappings{false};
std::atomic<bool> refused_memory{false};
}  // namespace

void refuse_huge_page_mappings(bool refuse) noexcept {
  refused_mappings.store(refuse, std::memory_order_relaxed);
}

void refuse_huge_pages(bool refuse) noexcept {
  refused_memory.store(refuse, std::memory_order_relaxed);
}

void* heap_pages(std::size_t bytes) {
  const std::size_t length = bytes == 0 ? 1 : bytes;
  if (length > std::numeric_limits<std::size_t>::max() - kHeapOffset) throw std::bad_alloc();
  char* const p =
      static_cast<char*>(::operator new(length + kHeapOffset, kHeapAlign)) + kHeapOffset;
  std::memset(p, 0, length);
  return p;
}

}  // namespace detail

void* allocate_huge_pages(std::size_t bytes) {
  // The tests can refuse all such memory (refuse_huge_pages): then this
  // throws as the heap does when it has none.
  if (detail::refused_memory.load(std::memory_order_relaxed)) throw std::bad_alloc();
#if defined(__linux__)
  if (bytes <= std::numeric_limits<std::size_t>::max() - 2 * kHugePage) {
    const std::size_t length = huge_length(bytes);
    // A refusal the tests ask for (refuse_huge_page_mappings) takes the path of
    // a refusal by the system.
    void* const raw = detail::refused_mappings.load(std::memory_order_relaxed)
                          ? MAP_FAILED
                          : mmap(nullptr,
                                 length + kHugePage,
                                 PROT_READ | PROT_WRITE,
                                 MAP_PRIVATE | MAP_ANONYMOUS,
                                 -1,
                                 0);
    if (raw != MAP_FAILED) {
      // Its huge-page-aligned part.
      const std::uintptr_t start = reinterpret_cast<std::uintptr_t>(raw);
      const std::uintptr_t at    = (start + kHugePage - 1) & ~std::uintptr_t{kHugePage - 1};
      if (at != start) munmap(raw, at - start);
      munmap(reinterpret_cast<void*>(at + length), start + kHugePage - at);
      char* const p = reinterpret_cast<char*>(at);
      if (!huge_pages_off()) {
        // A huge page at the first touch of each, else a collapse of the small
        // pages that touch made (MADV_COLLAPSE fails harmlessly before Linux 6.1).
        madvise(p, length, MADV_HUGEPAGE);
        for (std::size_t o = 0; o < length; o += kHugePage) static_cast<volatile char*>(p)[o] = 0;
        madvise(p, length, kMadvCollapse);
      }
      return p;
    }
  }
#endif
  return detail::heap_pages(bytes);
}

void free_huge_pages(void* p, std::size_t bytes) noexcept {
  if (p == nullptr) return;
#if defined(__linux__)
  // A mapping starts at a 2 MiB boundary; heap memory never does.
  if (reinterpret_cast<std::uintptr_t>(p) % kHugePage == 0) {
    munmap(p, huge_length(bytes));
    return;
  }
#endif
  (void)bytes;
  ::operator delete(static_cast<char*>(p) - detail::kHeapOffset, detail::kHeapAlign);
}

struct CandidateSet::Impl final : detail::CellCacheSource {
  // The cache of one cell, counted against the cache limit while present.
  struct Slot final : detail::CacheEntry {
    std::mutex mutex;  // guards cache
    std::mutex build;  // held while the cache is built
    std::shared_ptr<const detail::CellCache> cache;

    Slot()                       = default;
    Slot(const Slot&)            = delete;
    Slot& operator=(const Slot&) = delete;
    ~Slot() { detail::CacheBudget::instance().forget(*this); }

    void drop() noexcept override {
      std::shared_ptr<const detail::CellCache> released;
      std::lock_guard<std::mutex> lock(mutex);
      released.swap(cache);
    }

    std::shared_ptr<const detail::CellCache> current() {
      std::lock_guard<std::mutex> lock(mutex);
      return cache;
    }
  };
  // FeatureCatalog::inter_kernel of every key, for the data types and device
  // of the first ranking that scores a config.
  struct KernelPart {
    std::once_flag once;
    DataType a = DataType::None, b = DataType::None, mi = DataType::None;
    double lds = 0.0;
    std::vector<float> values;
    bool built = false;                       // under hot_mutex
    std::atomic<const float*> copy{nullptr};  // of `values`, in the HotArena
  };

  ModelPtr model;
  std::vector<Config> configs;
  PoolOptions options;
  detail::PoolKeys keys;
  std::vector<float> item_features;  // keys x item_dim
  // (signature, key) of every key, ascending.
  std::vector<std::pair<detail::Signature, std::size_t>> signature_keys;
  // (view_key_hash, key) of every key, ascending (MLREC_v3).
  std::vector<std::pair<std::uint64_t, std::size_t>> view_key_keys;
  std::unique_ptr<Slot[]> slots;  // one per model cell
  std::vector<detail::CellBounds> bounds;
  mutable KernelPart kernel_part;
  // The block of the HotArena (hot_arena), which prepare() lays out once;
  // hot_mutex orders its publication and the kernel part's copy into it.
  struct HotBlock {
    void* data        = nullptr;
    std::size_t bytes = 0;
    ~HotBlock() { free_huge_pages(data, bytes); }
  };
  mutable HotBlock hot_block;
  mutable std::once_flag hot_once;
  mutable std::mutex hot_mutex;
  // The workgroups of each config's cluster, and the most of any config.
  std::vector<std::size_t> cluster;
  std::size_t max_cluster = 1;
  // Per cluster bound below max_cluster, the candidate set of the configs
  // that fit, and their positions in this pool (built on first use).
  struct Fitting {
    std::unique_ptr<CandidateSet> set;
    std::vector<std::size_t> position;
  };
  mutable std::mutex fitting_mutex;
  mutable std::map<std::size_t, std::shared_ptr<const Fitting>> fittings;

  // The pool of the configs `wgp_per_se` fits, or null where every config
  // fits (wgp_per_se 0: no bound).
  std::shared_ptr<const Fitting> fitting(std::size_t wgp_per_se) const {
    if (wgp_per_se == 0 || max_cluster <= wgp_per_se) return nullptr;
    std::lock_guard<std::mutex> lock(fitting_mutex);
    std::shared_ptr<const Fitting>& f = fittings[wgp_per_se];
    if (!f) {
      auto made      = std::make_shared<Fitting>();
      made->position = detail::fitting_positions(cluster, wgp_per_se);
      std::vector<Config> fit;
      fit.reserve(made->position.size());
      for (const std::size_t p : made->position) fit.push_back(configs[p]);
      made->set = std::make_unique<CandidateSet>(model, std::move(fit), options);
      detail::note_cluster_fit(wgp_per_se, configs.size() - made->position.size(), configs.size());
      f = std::move(made);
    }
    return f;
  }

  // Lays out a HotArena's pieces one after another at 64-byte boundaries from
  // `base`, at most `limit` bytes, or with `base` null only counts them (`at`).
  struct HotLayout {
    char* base;
    std::size_t limit;
    std::size_t at = 0;

    char* place(std::size_t bytes) {
      at            = (at + 63) & ~std::size_t{63};
      char* const p = base != nullptr ? base + at : nullptr;
      at += bytes;
      if (base != nullptr && at > limit) throw std::length_error("tilewright: arena overflow");
      return p;
    }
    template <class T, class A>
    detail::Span<T> copy(const std::vector<T, A>& v) {
      char* const p = place(v.size() * sizeof(T));
      detail::Span<T> s;
      if (p != nullptr && !v.empty()) {
        std::memcpy(p, v.data(), v.size() * sizeof(T));
        s.ptr   = reinterpret_cast<const T*>(p);
        s.count = v.size();
      }
      return s;
    }
    detail::BlockSpan copy(const detail::BlockMatrix& m) {
      detail::BlockSpan b(m);
      b.f32  = copy(m.f32);
      b.bf16 = copy(m.bf16);
      b.int8 = copy(m.int8);
      return b;
    }
    // In the order a ranking reads them.
    detail::WeightsView copy(const detail::CellWeights& w) {
      detail::WeightsView v(w);
      v.q_mean  = copy(w.q_mean);
      v.q_scale = copy(w.q_scale);
      v.q_lo    = copy(w.q_lo);
      v.q_hi    = copy(w.q_hi);
      v.q_w0    = copy(w.q_w0);
      v.q_b0    = copy(w.q_b0);
      v.q_w2    = copy(w.q_w2);
      v.q_b2    = copy(w.q_b2);
      v.q_w4    = copy(w.q_w4);
      v.q_b4    = copy(w.q_b4);
      v.x_mean  = copy(w.x_mean);
      v.x_scale = copy(w.x_scale);
      v.x_lo    = copy(w.x_lo);
      v.x_hi    = copy(w.x_hi);
      v.x_w0    = copy(w.x_w0);
      v.x_b0    = copy(w.x_b0);
      v.x_w2    = copy(w.x_w2);
      return v;
    }
  };

  // The HotArena's layout (detail::HotArena) from `base`, or its bytes with
  // `base` null; returns its bytes and, with `base`, sets *made.
  std::size_t lay_out_hot(char* base, std::size_t limit, const detail::HotArena** made) const {
    const std::size_t nc = model->cells.size();
    HotLayout l{base, limit};
    char* const header = l.place(sizeof(detail::HotArena));
    char* const cells  = l.place(nc * sizeof(detail::HotCell));
    detail::HotArena arena;
    arena.keys                  = &keys;
    arena.pool.first            = l.copy(keys.first);
    arena.pool.shape            = l.copy(keys.shape);
    arena.pool.member_begin     = l.copy(keys.member_begin);
    arena.pool.members          = l.copy(keys.members);
    arena.pool.key_of           = l.copy(keys.key_of);
    arena.pool.attribute_values = l.copy(keys.attribute_values);
    arena.pool.attribute_count  = keys.attribute_count;
    arena.inter_kernel_size     = keys.first.size() * model->catalog->inter_kernel_dim;
    arena.inter_kernel = reinterpret_cast<float*>(l.place(arena.inter_kernel_size * sizeof(float)));
    for (std::size_t c = 0; c < nc; ++c) {
      const std::shared_ptr<const detail::CellWeights> w = model->weights(c);
      const std::shared_ptr<const detail::CellCache> cc  = cache(c, *w, false);
      detail::HotCell h;
      h.whitelist.keys          = l.copy(cc->whitelist_keys);
      h.whitelist.n_shortlisted = cc->n_shortlisted;
      h.whitelist.slot          = l.copy(cc->slot);
      h.weights                 = l.copy(*w);
      h.whitelist.emb           = l.copy(cc->whitelist_emb);
      if (base == nullptr) continue;
      const detail::HotCell* const made_cell =
          new (cells + c * sizeof(detail::HotCell)) detail::HotCell(h);
      if (c == 0) arena.cells = made_cell;
    }
    if (base != nullptr) *made = new (header) detail::HotArena(arena);
    return l.at;
  }

  // With hot_mutex held: the kernel part's copy into the HotArena, once both
  // exist and the part holds values.
  void copy_kernel_part() const {
    const detail::HotArena* const arena = hot_arena.load(std::memory_order_relaxed);
    KernelPart& part                    = kernel_part;
    if (arena == nullptr || !part.built || part.values.empty() ||
        part.values.size() != arena->inter_kernel_size ||
        part.copy.load(std::memory_order_relaxed) != nullptr)
      return;
    std::memcpy(arena->inter_kernel, part.values.data(), part.values.size() * sizeof(float));
    part.copy.store(arena->inter_kernel, std::memory_order_release);
  }

  // Lays out and publishes the HotArena once. Without the memory for it,
  // rankings read the vectors themselves.
  void build_hot() const {
    std::call_once(hot_once, [&] {
      try {
        const std::size_t bytes      = lay_out_hot(nullptr, 0, nullptr);
        hot_block.data               = allocate_huge_pages(bytes);
        hot_block.bytes              = bytes;
        const detail::HotArena* made = nullptr;
        if (lay_out_hot(static_cast<char*>(hot_block.data), bytes, &made) != bytes) return;
        std::lock_guard<std::mutex> lock(hot_mutex);
        hot_arena.store(made, std::memory_order_release);
        copy_kernel_part();
      } catch (const std::exception&) {}
    });
  }

  void embed(const detail::Cell& cell,
             const detail::CellWeights& w,
             std::size_t key,
             std::vector<float>& hidden,
             std::vector<float>& norm,
             float* out) const {
    const std::size_t i_dim = model->item_dim;
    detail::item_embedding(detail::kernels(),
                           cell,
                           w,
                           &item_features[key * i_dim],
                           i_dim,
                           norm.data(),
                           hidden.data(),
                           out);
  }

  // The whitelisted keys of cell `cell_index` (`cell`), then the keys of the
  // stand-ins that join its whitelist on this pool, and their embeddings,
  // into `c`.
  void build_whitelist(std::size_t cell_index,
                       const detail::Cell& cell,
                       const detail::CellWeights& w,
                       detail::CellCache& c) const {
    const std::size_t nk    = keys.first.size();
    const std::size_t e     = cell.embed_dim;
    const auto by_signature = [](const std::pair<detail::Signature, std::size_t>& a,
                                 const std::pair<detail::Signature, std::size_t>& b) {
      return a.first < b.first;
    };
    const auto by_hash = [](const std::pair<std::uint64_t, std::size_t>& a,
                            const std::pair<std::uint64_t, std::size_t>& b) {
      return a.first < b.first;
    };
    std::vector<std::size_t>& wl = c.whitelist_keys;
    if (model->whitelist_tier) {
      for (const detail::Signature& sig : cell.signatures) {
        const auto range = std::equal_range(signature_keys.begin(),
                                            signature_keys.end(),
                                            std::make_pair(sig, std::size_t{0}),
                                            by_signature);
        for (auto it = range.first; it != range.second; ++it) wl.push_back(it->second);
      }
      for (std::uint64_t h : cell.view_key_hashes) {
        const auto range = std::equal_range(
            view_key_keys.begin(), view_key_keys.end(), std::make_pair(h, std::size_t{0}), by_hash);
        for (auto it = range.first; it != range.second; ++it) wl.push_back(it->second);
      }
    }
    std::sort(wl.begin(), wl.end());
    wl.erase(std::unique(wl.begin(), wl.end()), wl.end());
    if (!keys.trained.empty())
      wl.erase(std::remove_if(
                   wl.begin(), wl.end(), [&](std::size_t key) { return keys.trained[key] == 0; }),
               wl.end());
    c.n_shortlisted = wl.size();
    if (!standins.empty() && !standins[cell_index].empty()) {
      std::vector<std::size_t> extra;
      for (std::uint64_t h : standins[cell_index]) {
        const auto range = std::equal_range(
            view_key_keys.begin(), view_key_keys.end(), std::make_pair(h, std::size_t{0}), by_hash);
        for (auto it = range.first; it != range.second; ++it)
          if ((keys.trained.empty() || keys.trained[it->second] != 0) &&
              !std::binary_search(wl.begin(), wl.end(), it->second))
            extra.push_back(it->second);
      }
      std::sort(extra.begin(), extra.end());
      extra.erase(std::unique(extra.begin(), extra.end()), extra.end());
      wl.insert(wl.end(), extra.begin(), extra.end());
    }
    c.slot.assign(nk, detail::kNoSlot);
    c.whitelist_emb.resize(wl.size() * e);
    std::vector<float> hidden(cell.hidden_dim), norm(model->item_dim);
    for (std::size_t i = 0; i < wl.size(); ++i) {
      c.slot[wl[i]] = static_cast<std::uint32_t>(i);
      embed(cell, w, wl[i], hidden, norm, &c.whitelist_emb[i * e]);
    }
  }

  void build_possible(std::size_t cell_index, detail::CellCache& c) const {
    const long long forced = detail::env_knobs().force_cell;
    if (forced >= 0 && static_cast<unsigned long long>(forced) < model->cells.size()) return;
    const detail::CellBounds& b = bounds[cell_index];
    for (std::size_t key = 0; key < keys.first.size(); ++key) {
      const detail::KernelShape& k = keys.shape[key];
      if (!keys.trained.empty() && keys.trained[key] == 0) continue;
      if (detail::never_feasible(b, k, keys.nt_a, keys.nt_b, model->soft_rules)) continue;
      c.possible.push_back(static_cast<std::uint32_t>(key));
      c.possible_shape.push_back(
          {k.mt_m,
           k.mt_n,
           static_cast<std::uint16_t>(k.mt_k % 1024),
           static_cast<std::uint8_t>(detail::hint_class(k.cache_hints_a, k.cache_hints_b)),
           k.family});
      if (k.cache_hints_a != 0 || k.cache_hints_b != 0) {
        c.hinted_bounds.include(k);
        ++c.hinted_keys;
        if ((k.family & detail::kFamilyFallback) != 0 && (k.family & detail::kFamilyPlain) == 0) {
          c.kept_hinted.push_back(static_cast<std::uint32_t>(key));
          c.kept_configs += keys.member_begin[key + 1] - keys.member_begin[key];
        }
      } else {
        c.plain.push_back(static_cast<std::uint32_t>(key));
        c.plain_bounds.include(k);
        c.plain_configs += keys.member_begin[key + 1] - keys.member_begin[key];
      }
    }
    if (!c.kept_hinted.empty()) {
      c.plain_and_kept.resize(c.plain.size() + c.kept_hinted.size());
      std::merge(c.plain.begin(),
                 c.plain.end(),
                 c.kept_hinted.begin(),
                 c.kept_hinted.end(),
                 c.plain_and_kept.begin());
    }
    c.pruned = true;
  }

  std::shared_ptr<const detail::CellCache> cache(std::size_t cell_index,
                                                 const detail::CellWeights& w,
                                                 bool all_keys) const override {
    Slot& slot                  = slots[cell_index];
    detail::CacheBudget& budget = detail::CacheBudget::instance();
    const auto usable           = [&](const std::shared_ptr<const detail::CellCache>& c) {
      return c != nullptr && (c->all_keys || !all_keys);
    };
    std::shared_ptr<const detail::CellCache> c = slot.current();
    if (usable(c)) {
      budget.touch(slot);
      return c;
    }
    std::lock_guard<std::mutex> building(slot.build);
    c = slot.current();
    if (usable(c)) {
      budget.touch(slot);
      return c;
    }
    const detail::Cell& cell = model->cells[cell_index];
    const std::size_t e      = cell.embed_dim;
    auto built               = std::make_shared<detail::CellCache>();
    if (c != nullptr) {
      built->whitelist_keys = c->whitelist_keys;
      built->n_shortlisted  = c->n_shortlisted;
      built->slot           = c->slot;
      built->whitelist_emb  = c->whitelist_emb;
      built->possible       = c->possible;
      built->plain          = c->plain;
      built->kept_hinted    = c->kept_hinted;
      built->plain_and_kept = c->plain_and_kept;
      built->kept_configs   = c->kept_configs;
      built->possible_shape = c->possible_shape;
      built->plain_bounds   = c->plain_bounds;
      built->hinted_bounds  = c->hinted_bounds;
      built->plain_configs  = c->plain_configs;
      built->hinted_keys    = c->hinted_keys;
      built->pruned         = c->pruned;
    } else {
      build_whitelist(cell_index, cell, w, *built);
      build_possible(cell_index, *built);
    }
    if (all_keys) {
      // The rows of every view outside the cell's own whitelist: a stand-in
      // has a whitelist row as well, for the rankings it joins, and its row
      // here for those it does not (a tier that is not the whitelist).
      const auto shortlisted = [&](std::size_t key) {
        return built->slot[key] < built->n_shortlisted;
      };
      const std::size_t nv = keys.views();
      built->other_emb.assign((nv + 15) / 16 * 16 * e, 0.0f);
      std::vector<float> hidden(cell.hidden_dim), norm(model->item_dim), row(e);
      for (std::size_t v = 0; v < nv; ++v) {
        const std::size_t key = keys.first_of_view(v);
        if (shortlisted(key)) continue;
        embed(cell, w, key, hidden, norm, row.data());
        for (std::size_t j = 0; j < e; ++j)
          built->other_emb[(v / 16 * e + j) * 16 + v % 16] = row[j];
      }
      std::vector<std::size_t> kept;
      for (const std::uint32_t key : built->kept_hinted) {
        const std::size_t v = keys.view(key);
        if (!shortlisted(keys.first_of_view(v))) kept.push_back(v);
      }
      std::sort(kept.begin(), kept.end());
      kept.erase(std::unique(kept.begin(), kept.end()), kept.end());
      if (!kept.empty()) {
        built->kept_row.assign(nv, detail::kNoSlot);
        built->kept_emb.assign((kept.size() + 15) / 16 * 16 * e, 0.0f);
        built->kept_views = kept.size();
        for (std::size_t r = 0; r < kept.size(); ++r) {
          const std::size_t v = kept[r];
          built->kept_row[v]  = static_cast<std::uint32_t>(r);
          for (std::size_t j = 0; j < e; ++j)
            built->kept_emb[(r / 16 * e + j) * 16 + r % 16] =
                built->other_emb[(v / 16 * e + j) * 16 + v % 16];
        }
      }
      built->all_keys = true;
    }
    c = built;
    budget.publish(slot, detail::cache_bytes(*built), [&] {
      std::lock_guard<std::mutex> lock(slot.mutex);
      slot.cache = c;
    });
    return c;
  }

  void prepare_cell(int cell) const {
    if (cell < 0 || static_cast<std::size_t>(cell) >= model->cells.size()) return;
    const std::size_t c                                      = static_cast<std::size_t>(cell);
    const std::shared_ptr<const detail::CellWeights> weights = model->weights(c);
    cache(c, *weights, true);
  }

  const float* inter_kernel(const Problem& p, const detail::HwView& hw) const override {
    KernelPart& part = kernel_part;
    std::call_once(part.once, [&] {
      const detail::FeatureCatalog& cat = *model->catalog;
      const std::size_t d               = cat.inter_kernel_dim;
      part.a                            = p.a_dtype;
      part.b                            = p.b_dtype;
      part.mi                           = p.mi_dtype;
      part.lds                          = hw.LDS;
      part.values.resize(keys.first.size() * d);
      for (std::size_t key = 0; key < keys.first.size(); ++key)
        cat.inter_kernel(*model, p, configs[keys.first[key]], hw, &part.values[key * d]);
      std::lock_guard<std::mutex> lock(hot_mutex);
      part.built = true;
      copy_kernel_part();
    });
    if (p.a_dtype != part.a || p.b_dtype != part.b || p.mi_dtype != part.mi || hw.LDS != part.lds)
      return nullptr;
    const float* const copied = part.copy.load(std::memory_order_acquire);
    return copied != nullptr ? copied : part.values.data();
  }
};

CandidateSet::CandidateSet(ModelPtr model, std::vector<Config> configs, PoolOptions options) {
  if (!model) throw std::invalid_argument("tilewright::CandidateSet requires a model");
  detail::check_attributes(configs);
  detail::check_launch(*model, options.launch.get());
  const detail::FeatureCatalog& cat = *model->catalog;
  impl_                             = std::make_unique<Impl>();
  impl_->options                    = options;
  impl_->keys                       = detail::pool_keys(*model, configs, options.launch.get());
  impl_->cluster.reserve(configs.size());
  for (const Config& c : configs) {
    impl_->cluster.push_back(detail::cluster_workgroups(c));
    impl_->max_cluster = std::max(impl_->max_cluster, impl_->cluster.back());
  }
  impl_->configs = std::move(configs);
  const std::size_t nk              = impl_->keys.first.size();
  const std::size_t i_dim           = model->item_dim;
  const bool keyed_whitelist        = model->format_version >= 3;
  impl_->item_features.resize(nk * i_dim);
  impl_->signature_keys.reserve(nk);
  std::uint64_t view_key[detail::kMaxViewKeySize];
  for (std::size_t key = 0; key < nk; ++key) {
    const Config& c       = impl_->configs[impl_->keys.first[key]];
    const std::int64_t* a = impl_->keys.attributes(key);
    cat.item(*model, c, a, &impl_->item_features[key * i_dim]);
    impl_->signature_keys.emplace_back(detail::signature_of(c), key);
    if (keyed_whitelist) {
      cat.view_key(*model, c, a, view_key);
      impl_->view_key_keys.emplace_back(detail::view_key_hash(view_key, model->view_key_size), key);
    }
  }
  std::sort(impl_->signature_keys.begin(), impl_->signature_keys.end());
  std::sort(impl_->view_key_keys.begin(), impl_->view_key_keys.end());
  std::vector<std::uint64_t> hashes;
  if (model->drift_keep_ppm != 0 || !model->standins.empty()) {
    hashes.reserve(impl_->view_key_keys.size());
    for (const auto& vk : impl_->view_key_keys) hashes.push_back(vk.first);
  }
  if (model->drift_keep_ppm != 0) {
    std::size_t listed = 0, degraded = 0;
    std::uint64_t missing = 0;
    impl_->drift.assign(model->cells.size(), 0);
    for (std::size_t c = 0; c < model->cells.size(); ++c) {
      const detail::Cell& cell = model->cells[c];
      if (!detail::has_whitelist(*model, cell)) continue;
      ++listed;
      if (!detail::drift_degraded(*model, cell, hashes, &missing)) continue;
      impl_->drift[c] = 1;
      ++degraded;
    }
    if (degraded > 0 && detail::env_knobs().diag) {
      std::fprintf(stderr,
                   "[TILEWRIGHT_DIAG DRIFT] cells=%zu/%zu keep_ppm=%u missing=%llu\n",
                   degraded,
                   listed,
                   static_cast<unsigned>(model->drift_keep_ppm),
                   static_cast<unsigned long long>(missing));
      std::fflush(stderr);
    }
  }
  if (!model->standins.empty()) {
    std::size_t lacking = 0, with = 0, active = 0;
    std::uint64_t missing = 0;
    impl_->standins.assign(model->cells.size(), {});
    for (std::size_t c = 0; c < model->cells.size(); ++c) {
      if (!detail::has_whitelist(*model, model->cells[c])) continue;
      std::uint64_t lost       = 0;
      impl_->standins[c]       = detail::active_standins(*model, c, hashes, &lost);
      const std::size_t joined = impl_->standins[c].size();
      lacking += lost > 0 ? 1 : 0;
      with += joined > 0 ? 1 : 0;
      active += joined;
      missing += lost;
    }
    if (lacking > 0 && detail::env_knobs().diag) {
      std::fprintf(stderr,
                   "[TILEWRIGHT_DIAG STANDINS] cells=%zu/%zu standins=%zu missing=%llu\n",
                   with,
                   lacking,
                   active,
                   static_cast<unsigned long long>(missing));
      std::fflush(stderr);
    }
  }
  impl_->slots  = std::make_unique<Impl::Slot[]>(model->cells.size());
  impl_->bounds = detail::cell_bounds(*model);
  impl_->model  = std::move(model);
}

CandidateSet::~CandidateSet() = default;

const Model& CandidateSet::model() const noexcept { return *impl_->model; }

const std::vector<Config>& CandidateSet::configs() const noexcept { return impl_->configs; }

std::size_t CandidateSet::untrained_keys() const noexcept { return impl_->keys.untrained; }

std::size_t CandidateSet::untrained_configs() const noexcept {
  const detail::PoolKeys& keys = impl_->keys;
  std::size_t n                = 0;
  for (std::size_t key = 0; key < keys.trained.size(); ++key)
    if (keys.trained[key] == 0) n += keys.member_begin[key + 1] - keys.member_begin[key];
  return n;
}

std::vector<std::size_t> CandidateSet::degraded_cells() const {
  std::vector<std::size_t> cells;
  for (std::size_t c = 0; c < impl_->drift.size(); ++c)
    if (impl_->drift[c] != 0) cells.push_back(c);
  return cells;
}

std::vector<std::size_t> CandidateSet::standin_cells() const {
  std::vector<std::size_t> cells;
  for (std::size_t c = 0; c < impl_->standins.size(); ++c)
    if (!impl_->standins[c].empty()) cells.push_back(c);
  return cells;
}

std::vector<std::uint64_t> CandidateSet::standins(std::size_t cell) const {
  if (cell >= impl_->standins.size()) return {};
  return impl_->standins[cell];
}

std::vector<Result> CandidateSet::rank(const Problem& problem,
                                       const Hardware& hardware,
                                       std::size_t min_scored) const {
  return rank(problem, hardware, ExecutionContext{}, min_scored, nullptr);
}

std::vector<Result> CandidateSet::rank(const Problem& problem,
                                       const Hardware& hardware,
                                       const ExecutionContext& context,
                                       std::size_t min_scored,
                                       const std::vector<double>* prior) const {
  if (const auto fit = impl_->fitting(hardware.device.wgp_per_se)) {
    std::vector<double> storage;
    std::vector<Result> results = fit->set->rank(
        problem,
        hardware,
        context,
        min_scored,
        detail::fitting_prior(prior, fit->position, impl_->configs.size(), storage));
    detail::widen_results(results, fit->position, impl_->configs.size(), true);
    return results;
  }
  return detail::rank_all(*impl_->model,
                          problem,
                          hardware,
                          context,
                          impl_->configs,
                          &impl_->keys,
                          min_scored,
                          impl_->options.tie_break,
                          prior,
                          impl_.get(),
                          impl_->options.launch.get(),
                          impl_->options.envelope_cascade_keys);
}

std::vector<Result> CandidateSet::rank_top(const Problem& problem,
                                           const Hardware& hardware,
                                           const ExecutionContext& context,
                                           std::size_t k,
                                           const std::vector<double>* prior) const {
  std::vector<Result> results;
  rank_top(problem, hardware, context, k, results, prior);
  return results;
}

void CandidateSet::rank_top(const Problem& problem,
                            const Hardware& hardware,
                            const ExecutionContext& context,
                            std::size_t k,
                            std::vector<Result>& out,
                            const std::vector<double>* prior) const {
  if (const auto fit = impl_->fitting(hardware.device.wgp_per_se)) {
    std::vector<double> storage;
    fit->set->rank_top(
        problem,
        hardware,
        context,
        k,
        out,
        detail::fitting_prior(prior, fit->position, impl_->configs.size(), storage));
    detail::widen_results(out, fit->position, impl_->configs.size(), false);
    return;
  }
  detail::rank_pool(*impl_->model,
                    problem,
                    hardware,
                    context,
                    impl_->configs,
                    &impl_->keys,
                    k,
                    impl_->options.tie_break,
                    prior,
                    impl_.get(),
                    impl_->options.launch.get(),
                    impl_->options.envelope_cascade_keys,
                    detail::Output{out, k, false});
}

void CandidateSet::prepare(const std::vector<int>& cells) const {
  for (int cell : cells) impl_->prepare_cell(cell);
}

void CandidateSet::prepare() const {
  for (std::size_t cell = 0; cell < impl_->model->cells.size(); ++cell)
    impl_->prepare_cell(static_cast<int>(cell));
  impl_->build_hot();
}

void CandidateSet::prepare(const Problem& problem, const Hardware& hardware) const {
  const Model& model = *impl_->model;
  impl_->prepare_cell(detail::route_cell(model, problem));
  if (detail::valid_hardware(detail::served_hardware(model, hardware)) && !impl_->configs.empty())
    impl_->inter_kernel(problem, detail::hw_view(model, hardware, ExecutionContext{}));
}

std::vector<Result> rank_configs(const Model& model,
                                 const Problem& problem,
                                 const Hardware& hardware,
                                 const std::vector<Config>& configs,
                                 std::size_t min_scored) {
  return rank_configs(
      model, problem, hardware, ExecutionContext{}, configs, min_scored, TieBreak::PoolOrder);
}

std::vector<Result> rank_configs(const Model& model,
                                 const Problem& problem,
                                 const Hardware& hardware,
                                 const ExecutionContext& context,
                                 const std::vector<Config>& configs,
                                 std::size_t min_scored,
                                 TieBreak tie_break,
                                 const std::vector<double>* prior) {
  detail::check_attributes(configs);
  return detail::rank_fitting(
      model, problem, hardware, context, configs, min_scored, tie_break, prior, nullptr, 0);
}

std::vector<Result> rank_configs(const Model& model,
                                 const Problem& problem,
                                 const Hardware& hardware,
                                 const ExecutionContext& context,
                                 const std::vector<Config>& configs,
                                 const PoolOptions& options,
                                 std::size_t min_scored,
                                 const std::vector<double>* prior) {
  detail::check_attributes(configs);
  detail::check_launch(model, options.launch.get());
  return detail::rank_fitting(model,
                              problem,
                              hardware,
                              context,
                              configs,
                              min_scored,
                              options.tie_break,
                              prior,
                              options.launch.get(),
                              options.envelope_cascade_keys);
}

bool supports(const Model& model,
              const ExecutionContext& context,
              const Hardware& hardware) noexcept {
  return model.catalog->supports(model, context, hardware);
}

std::optional<ExecutionContext> scoring_context(const Model& model,
                                                const ExecutionContext& context,
                                                const Hardware& hardware) noexcept {
  return model.catalog->scoring_context(model, context, hardware);
}

const char* device_axis_name(DeviceAxis axis) noexcept {
  switch (axis) {
    case DeviceAxis::UsableCus: return "usable_cus";
    case DeviceAxis::Xccs: return "xccs";
    case DeviceAxis::CusPerXcc: return "cus_per_xcc";
    case DeviceAxis::MemoryBytesPerCuCycle: return "memory_bytes_per_cu_cycle";
    case DeviceAxis::L2BytesPerCu: return "l2_bytes_per_cu";
    case DeviceAxis::EngineClockKhz: return "engine_clock_khz";
    case DeviceAxis::SePerXcc: return "se_per_xcc";
    case DeviceAxis::WgpPerSe: return "wgp_per_se";
    case DeviceAxis::MemoryPartitions: return "memory_partitions";
    case DeviceAxis::LlcBytesPerCu: return "llc_bytes_per_cu";
    case DeviceAxis::Count: break;
  }
  return "";
}

std::vector<DeviceAxisValue> device_envelope_check(const Model& model,
                                                   const Hardware& hardware,
                                                   const ExecutionContext& context) {
  std::vector<DeviceAxisValue> out;
  if (model.device_envelope.empty()) return out;
  const Hardware served = detail::served_hardware(model, hardware);
  if (!detail::valid_hardware(served)) return out;
  std::optional<ExecutionContext> scoring = model.catalog->scoring_context(model, context, served);
  if (!scoring) {
    // A mode the model does not serve: the axes of the same CU budget in the
    // first schedule and summation order it does.
    ExecutionContext served_mode = context;
    for (unsigned s = 0; s < 3; ++s)
      if (((model.schedules >> s) & 1u) != 0) {
        served_mode.schedule = static_cast<Schedule>(s);
        break;
      }
    served_mode.uniform_summation_order = (model.uso_modes & 1u) == 0;
    scoring = model.catalog->scoring_context(model, served_mode, served);
  }
  if (!scoring) return out;
  double axes[detail::kDeviceAxes];
  detail::device_axes(
      served, static_cast<double>(detail::effective_cus(*scoring, served)), axes);
  for (const AxisRange& r : model.device_envelope) {
    DeviceAxisValue v;
    v.axis    = r.axis;
    v.value   = axes[static_cast<std::size_t>(r.axis)];
    v.lo      = r.lo;
    v.hi      = r.hi;
    v.outside = !(v.value >= r.lo && v.value <= r.hi);
    v.served  = v.outside && detail::clamped_axis(r.axis) ? std::min(std::max(v.value, r.lo), r.hi)
                                                         : v.value;
    out.push_back(v);
  }
  return out;
}

std::vector<std::string> attribute_names(const Model& model) {
  std::vector<std::string> names;
  for (const std::string& name : model.attribute_reads)
    if (std::find(names.begin(), names.end(), name) == names.end()) names.push_back(name);
  return names;
}

const char* feature_catalog_hash() noexcept { return detail::v2_catalog().hash; }

std::vector<std::string> feature_catalog_hashes() {
  return {detail::v2_catalog().hash,
          detail::v3_catalog().hash,
          detail::v4_catalog().hash,
          detail::v5_catalog().hash};
}

ModelInfo describe(const Model& model) {
  ModelInfo info;
  info.arch                     = model.arch;
  info.feature_catalog_hash     = model.feature_hash;
  info.weight_type              = model.weight_type;
  info.n_cells                  = model.cells.size();
  info.n_splits                 = model.splits.size();
  info.format_version           = model.format_version;
  info.feature_spec_hash        = model.feature_spec_hash;
  info.query_dim                = model.query_dim;
  info.item_dim                 = model.item_dim;
  info.inter_dim                = model.inter_dim;
  info.min_cu_fraction          = model.min_cu_fraction;
  info.max_cu_fraction          = model.max_cu_fraction;
  info.schedules                = model.schedules;
  info.min_effective_cus        = model.min_effective_cus;
  info.uso_modes                = model.uso_modes;
  info.cascade_keys             = model.cascade_keys;
  info.whitelist_tier           = model.whitelist_tier;
  info.launch_keys              = model.launch_keys;
  info.small_batched_rule       = model.soft_rules.small_batched_one_tile;
  info.dot2_rule                = model.soft_rules.dot2_small_m;
  info.non_temporal_rule        = model.soft_rules.non_temporal;
  info.non_temporal_family_rule = model.soft_rules.non_temporal_family;
  info.alignment_veto           = model.alignment_veto;
  info.clip                     = model.clip;
  info.bank                     = model.bank;
  info.trained_key_gate         = model.trained_key_gate;
  info.trained_keys             = model.trained_keys.size();
  info.drift_keep_ppm           = model.drift_keep_ppm;
  info.kernel_guards            = model.kernel_guards;
  info.standin_lists            = model.standins.size();
  for (const detail::StandInList& s : model.standins)
    info.standin_depth = std::max<std::size_t>(info.standin_depth, s.n);
  for (std::size_t b = 0; b < detail::kBaseCells; ++b)
    if (model.base_nodes[b] < 0) ++info.uncovered_base_labels;
  info.device_envelope = model.device_envelope;
  info.training_device = model.training_device;
  info.provenance   = model.provenance;
  info.packed_bytes = model.payload.size();
  for (std::size_t c = 0; c < model.cells.size(); ++c)
    info.expanded_bytes += detail::cell_weight_bytes(model, c);
  return info;
}

int route(const Model& model, const Problem& problem) noexcept {
  return detail::route_cell(model, problem);
}

std::string cell_label(const Model& model, int cell) {
  if (cell < 0 || static_cast<std::size_t>(cell) >= model.cells.size()) return std::string();
  return model.cells[static_cast<std::size_t>(cell)].label;
}

Features compute_features(const Model& model,
                          const Problem& problem,
                          const Config& config,
                          const Hardware& hardware) {
  return compute_features(model, problem, config, hardware, ExecutionContext{});
}

Features compute_features(const Model& model,
                          const Problem& problem,
                          const Config& config,
                          const Hardware& hardware,
                          const ExecutionContext& context) {
  return compute_features(model, problem, config, hardware, context, LaunchPlan{});
}

Features compute_features(const Model& model,
                          const Problem& problem,
                          const Config& config,
                          const Hardware& hardware,
                          const ExecutionContext& context,
                          const LaunchPlan& plan) {
  Features f;
  if (!detail::valid_hardware(detail::served_hardware(model, hardware))) return f;
  const detail::FeatureCatalog& cat = *model.catalog;
  const detail::HwView hw           = detail::hw_view(model, hardware, context);
  std::int64_t attrs[detail::kMaxAttributeReads];
  detail::read_attributes(model, config, attrs);
  f.query.resize(cat.query_dim);
  f.item.resize(model.item_dim);
  f.interaction.resize(cat.inter_dim);
  cat.query(problem, hw, f.query.data());
  cat.item(model, config, attrs, f.item.data());
  cat.inter(model, problem, config, attrs, hw, plan, f.interaction.data());
  return f;
}

}  // namespace tilewright
