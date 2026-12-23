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
#include <fstream>
#include <functional>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <sstream>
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
// exactly when the candidate is better: a larger term (order_value), or an
// equal one and a smaller index.
inline std::uint64_t order_key(float v, std::size_t c) {
  return (std::uint64_t{order_value(v)} << 32) | (0xFFFFFFFFull - static_cast<std::uint32_t>(c));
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

// The allocator of matrices in the BlockWeights layout, whose block rows of
// 16 floats are then each one cache line.
template <class T>
struct LineAllocator {
  using value_type = T;
  LineAllocator()  = default;
  template <class U>
  LineAllocator(const LineAllocator<U>&) noexcept {}
  T* allocate(std::size_t n) {
    return static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t{64}));
  }
  void deallocate(T* p, std::size_t) noexcept { ::operator delete(p, std::align_val_t{64}); }
  template <class U>
  bool operator==(const LineAllocator<U>&) const noexcept {
    return true;
  }
  template <class U>
  bool operator!=(const LineAllocator<U>&) const noexcept {
    return false;
  }
};
using BlockRows = std::vector<float, LineAllocator<float>>;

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
  BlockRows other_emb;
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
  BlockRows kept_emb;
  std::size_t kept_views = 0;
  // With `all_keys` and FirstPassRows::Int8 (fill_int8_rows): other_emb at
  // int8 in its layout, q standing for other_scale8[v] * q in the row of view
  // v, which the first pass of a cascade reads; and other_emb's rows in fp32
  // one after another (view v from v * embed_dim), whose embedding terms the
  // full score of the keys the cascade keeps reads. Empty otherwise.
  std::vector<std::int8_t, LineAllocator<std::int8_t>> other_emb8;
  BlockRows other_scale8, other_rows;
};

inline std::size_t cache_bytes(const CellCache& c) noexcept {
  return sizeof(CellCache) + c.whitelist_keys.size() * sizeof(std::size_t) +
         (c.slot.size() + c.possible.size() + c.plain.size() + c.kept_hinted.size() +
          c.plain_and_kept.size() + c.kept_row.size()) *
             sizeof(std::uint32_t) +
         c.possible_shape.size() * sizeof(CellCache::Possible) +
         (c.whitelist_emb.size() + c.other_emb.size() + c.kept_emb.size() + c.other_scale8.size() +
          c.other_rows.size()) *
             sizeof(float) +
         c.other_emb8.size();
}

// c.other_emb8, c.other_scale8 and c.other_rows from c.other_emb, which holds
// `views` rows of `e` values: per view, scale = (largest magnitude of its row)
// / 127, 1 for a row of zeros and NaN for a row with a value that is not
// finite, and q = x / scale rounded to the nearest, ties to even (0 in a row
// that is not finite), within [-127, 127].
inline void fill_int8_rows(CellCache& c, std::size_t views, std::size_t e) {
  const std::size_t padded = (views + 15) / 16 * 16;
  c.other_emb8.assign(padded * e, 0);
  c.other_scale8.assign(padded, 1.0f);
  c.other_rows.assign(views * e, 0.0f);
  for (std::size_t v = 0; v < views; ++v) {
    const auto at    = [&](std::size_t j) { return (v / 16 * e + j) * 16 + v % 16; };
    float most       = 0.0f;
    bool finite_row  = true;
    for (std::size_t j = 0; j < e; ++j) {
      const float x           = c.other_emb[at(j)];
      c.other_rows[v * e + j] = x;
      finite_row              = finite_row && std::isfinite(x);
      most                    = std::max(most, std::fabs(x));
    }
    if (!finite_row) {
      c.other_scale8[v] = std::numeric_limits<float>::quiet_NaN();
      continue;
    }
    const float scale = most > 0.0f ? most / 127.0f : 1.0f;
    c.other_scale8[v] = scale;
    for (std::size_t j = 0; j < e; ++j)
      c.other_emb8[at(j)] = static_cast<std::int8_t>(
          std::min(std::max(std::nearbyint(c.other_emb[at(j)] / scale), -127.0f), 127.0f));
  }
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

// What a FirstPassPrior reads of a pool's keys: per key, its first config's
// macro tile, depth and cluster sides (each at least 1), as indices into the
// pool's distinct values, so that a ranking computes what depends on the
// problem once per distinct value. A pool with more distinct values of one
// kind than 16-bit indices hold is not `valid` and ranks without its prior.
struct PriorPool {
  struct Key {
    std::uint16_t m, n, depth, m_side, n_side, size;
  };
  std::vector<std::uint64_t> tile_m, tile_n, depth, size;  // distinct, ascending
  // Distinct (index into tile_m, cluster_dim_x) and (index into tile_n,
  // cluster_dim_y), ascending.
  std::vector<std::pair<std::uint32_t, std::uint64_t>> m_side, n_side;
  std::vector<Key> key;
  // The distinct (m, n) of the keys (pairs) and their distinct (m_side,
  // n_side) (sides), ascending; a side lies in one pair and has one size. A
  // ranking computes what depends on the problem and a pair or a side once
  // per pair and per side.
  struct Pair {
    std::uint16_t m, n;
  };
  struct Side {
    std::uint32_t pair;
    std::uint16_t m_side, n_side, size;
  };
  std::vector<Pair> pairs;
  std::vector<Side> sides;
  std::vector<std::uint32_t> key_pair, key_side;  // per key
  bool valid = false;
};

namespace {

// The attribute `name` of `c`, at least 1 and at most 2^20; 1 without it.
std::uint64_t side_of(const Config& c, const char* name) {
  for (const Attribute& a : c.attributes)
    if (a.name == name)
      return static_cast<std::uint64_t>(std::clamp<std::int64_t>(a.value, 1, std::int64_t{1} << 20));
  return 1;
}

template <class T>
std::vector<T> distinct(std::vector<T> v) {
  std::sort(v.begin(), v.end());
  v.erase(std::unique(v.begin(), v.end()), v.end());
  return v;
}

template <class T>
std::size_t position_of(const std::vector<T>& sorted, const T& v) {
  return static_cast<std::size_t>(std::lower_bound(sorted.begin(), sorted.end(), v) - sorted.begin());
}

}  // namespace

PriorPool prior_pool(const std::vector<Config>& configs, const PoolKeys& keys) {
  const std::size_t nk = keys.first.size();
  std::vector<std::uint64_t> m(nk), n(nk), depth(nk), x(nk), y(nk), size(nk);
  for (std::size_t key = 0; key < nk; ++key) {
    const Config& c = configs[keys.first[key]];
    m[key]          = std::max<std::uint64_t>(c.mt.m, 1);
    n[key]          = std::max<std::uint64_t>(c.mt.n, 1);
    depth[key]      = std::max<std::uint64_t>(c.mt.k, 1);
    x[key]          = side_of(c, "cluster_dim_x");
    y[key]          = side_of(c, "cluster_dim_y");
    size[key]       = x[key] * y[key];
  }
  PriorPool p;
  p.tile_m = distinct(m);
  p.tile_n = distinct(n);
  p.depth  = distinct(depth);
  p.size   = distinct(size);
  std::vector<std::pair<std::uint32_t, std::uint64_t>> ms(nk), ns(nk);
  for (std::size_t key = 0; key < nk; ++key) {
    ms[key] = {static_cast<std::uint32_t>(position_of(p.tile_m, m[key])), x[key]};
    ns[key] = {static_cast<std::uint32_t>(position_of(p.tile_n, n[key])), y[key]};
  }
  p.m_side = distinct(ms);
  p.n_side = distinct(ns);
  constexpr std::size_t kMost = std::size_t{1} << 16;
  if (p.tile_m.size() > kMost || p.tile_n.size() > kMost || p.depth.size() > kMost ||
      p.size.size() > kMost || p.m_side.size() > kMost || p.n_side.size() > kMost)
    return p;
  p.key.resize(nk);
  for (std::size_t key = 0; key < nk; ++key)
    p.key[key] = {static_cast<std::uint16_t>(position_of(p.tile_m, m[key])),
                  static_cast<std::uint16_t>(position_of(p.tile_n, n[key])),
                  static_cast<std::uint16_t>(position_of(p.depth, depth[key])),
                  static_cast<std::uint16_t>(position_of(p.m_side, ms[key])),
                  static_cast<std::uint16_t>(position_of(p.n_side, ns[key])),
                  static_cast<std::uint16_t>(position_of(p.size, size[key]))};
  // Pairs and sides by their indices, as 32-bit codes.
  std::vector<std::uint32_t> pair_code(nk), side_code(nk);
  for (std::size_t key = 0; key < nk; ++key) {
    const PriorPool::Key& q = p.key[key];
    pair_code[key]          = std::uint32_t{q.m} << 16 | q.n;
    side_code[key]          = std::uint32_t{q.m_side} << 16 | q.n_side;
  }
  const std::vector<std::uint32_t> pairs = distinct(pair_code), sides = distinct(side_code);
  p.pairs.reserve(pairs.size());
  for (const std::uint32_t code : pairs)
    p.pairs.push_back({static_cast<std::uint16_t>(code >> 16), static_cast<std::uint16_t>(code & 0xFFFFu)});
  p.sides.reserve(sides.size());
  for (const std::uint32_t code : sides) {
    const std::size_t a = code >> 16, b = code & 0xFFFFu;
    const std::uint32_t pair = std::uint32_t{p.m_side[a].first} << 16 | p.n_side[b].first;
    p.sides.push_back({static_cast<std::uint32_t>(position_of(pairs, pair)),
                       static_cast<std::uint16_t>(a),
                       static_cast<std::uint16_t>(b),
                       static_cast<std::uint16_t>(position_of(p.size, p.m_side[a].second * p.n_side[b].second))});
  }
  p.key_pair.resize(nk);
  p.key_side.resize(nk);
  for (std::size_t key = 0; key < nk; ++key) {
    p.key_pair[key] = static_cast<std::uint32_t>(position_of(pairs, pair_code[key]));
    p.key_side[key] = static_cast<std::uint32_t>(position_of(sides, side_code[key]));
  }
  p.valid = true;
  return p;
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
  // For a pool with a filter: (Config::index, position) of every config,
  // ascending (index_order), empty when each config's index is its
  // position. Set once, before the source ranks.
  std::vector<std::pair<std::size_t, std::size_t>> by_index;
  // For a pool with a first-pass prior (`has_prior`): what it reads of the
  // pool's keys. Set once, before the source ranks.
  PriorPool prior;
  bool has_prior = false;
  // For a pool whose filter decides by cell (ConfigFilter::by_cell): per
  // model cell, a mark per key the filter leaves out with every config
  // (empty: none), and the positions of the configs it leaves out of keys
  // that keep others. Set once, before the source ranks.
  std::vector<std::vector<unsigned char>> cut_keys;
  std::vector<std::vector<std::size_t>> cut_partial;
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
  // Of a ranking whose pool's filter leaves configs out (ConfigFilter): config
  // c is out when cut[c] == cut_epoch, key k holds one when cut_key[k] ==
  // cut_epoch, and then cut_kept[k] of its configs are left in. They have an
  // epoch of their own, which a ranking keeps when it builds its tiers again.
  // `filtered` holds the indices the filter gives, `filtered_at` their
  // positions in the pool.
  std::uint32_t cut_epoch = 0;
  ScratchVector<std::uint32_t> cut, cut_key;
  ScratchVector<std::size_t> cut_kept;
  std::vector<std::size_t> filtered, filtered_at;
  // Without a source, a by-cell filter's masked keys and its other configs'
  // positions (ConfigFilter::by_cell); and a tier without its masked keys.
  std::vector<unsigned char> cell_mask;
  std::vector<std::size_t> cell_partial, cell_count;
  ScratchVector<std::size_t> unmasked;
  // Of a ranking whose cascade a first-pass prior orders: the candidates'
  // first-pass scores, PriorTerms' values per distinct value of the pool and
  // per pair and side (PriorPool), and the candidates' sums of terms.
  ScratchVector<float> stage1;
  ScratchVector<double> prior_reals, prior_groups, prior_sums;
  ScratchVector<std::uint64_t> prior_counts;
  // Of a cascade: the candidates' embedding terms and order values in the
  // order of the candidates, and the most of each group of values.
  ScratchVector<float> cascade_terms;
  ScratchVector<std::uint32_t> order_values, group_most;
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

  // The cut epoch of a new ranking over `n` configs in `nk` keys.
  std::uint32_t next_cut(std::size_t n, std::size_t nk) {
    if (cut.size() < n) cut.resize(n, 0);
    if (cut_key.size() < nk) {
      cut_key.resize(nk, 0);
      cut_kept.resize(nk, 0);
    }
    if (cut_epoch >= kMaxEpoch) {
      std::fill(cut.begin(), cut.end(), 0u);
      std::fill(cut_key.begin(), cut_key.end(), 0u);
      cut_epoch = 0;
    }
    return ++cut_epoch;
  }
};

Scratch& scratch() {
  thread_local Scratch s;
  return s;
}

// Keeps in `candidates` (ascending, more than `width` > 0, each below 2^32)
// the `width` whose keys (value[i] << 32) | (0xFFFFFFFF - candidates[i]) are
// largest, ascending: what select_largest keeps of every candidate's key
// (order_key, of a term whose order_value is value[i]). With enough
// candidates only those whose value reaches a threshold take part: the
// width-th largest of the most of each of at least 2 * width groups of them.
// At least `width` candidates reach it, so the kept candidates, whose values
// are at least the width-th largest key's, are among them.
void keep_largest(const Kernels& k,
                  const ScratchVector<std::uint32_t>& value,
                  ScratchVector<std::size_t>& candidates,
                  std::size_t width,
                  Scratch& s) {
  const std::size_t n                   = candidates.size();
  const std::size_t groups              = (2 * width + 15) / 16 * 16;
  ScratchVector<std::uint64_t>& ordered = s.ordered;
  ordered.resize(n + 8);  // keys_at_least may store 8 keys past those it keeps
  std::uint32_t threshold = 0;
  if (n >= 2 * groups) {
    ScratchVector<std::uint32_t>& most = s.group_most;
    most.resize(groups);
    k.group_most(value.data(), n, groups, most.data());
    std::nth_element(most.begin(),
                     most.begin() + static_cast<std::ptrdiff_t>(width - 1),
                     most.end(),
                     std::greater<std::uint32_t>());
    threshold = most[width - 1];
  }
  const std::size_t count = k.keys_at_least(value.data(), candidates.data(), n, threshold, ordered.data());
  s.spare.resize(count);
  select_largest(ordered.data(), count, width, s.spare.data());
  candidates.resize(width);
  for (std::size_t i = 0; i < width; ++i) candidates[i] = order_key_index(ordered[i]);
  std::sort(candidates.begin(), candidates.end());
}

// Natural logs of the counts below kLogCounts, at their index.
constexpr std::uint64_t kLogCounts = 4096;

const double* log_counts() {
  static const std::vector<double> table = [] {
    std::vector<double> t(kLogCounts, 0.0);
    for (std::uint64_t i = 1; i < kLogCounts; ++i) t[i] = std::log(static_cast<double>(i));
    return t;
  }();
  return table.data();
}

// v >= 1.
inline double log_count(const double* table, std::uint64_t v) {
  return v < kLogCounts ? table[v] : std::log(static_cast<double>(v));
}

// The base-2 log of `v` when it is a power of two, else 64.
inline std::uint64_t shift_of(std::uint64_t v) {
  if (v == 0 || (v & (v - 1)) != 0) return 64;
  std::uint64_t s = 0;
  while ((std::uint64_t{1} << s) != v) ++s;
  return s;
}

// ceil(v / d) for v, d >= 1, with `shift` = shift_of(d).
inline std::uint64_t ceil_div(std::uint64_t v, std::uint64_t d, std::uint64_t shift) {
  return (shift < 64 ? (v - 1) >> shift : (v - 1) / d) + 1;
}

// A FirstPassPrior's weighted sum of terms (PriorFeature) for the keys of a
// pool (PriorPool) in one ranking. start() computes what depends on the
// problem once per distinct value of the pool, into `reals` and `counts`.
class PriorTerms {
 public:
  // False, leaving the ranking to the embedding term, where the pool is not
  // valid, the context has no usable CU or a tile count could exceed 2^62.
  bool start(const FirstPassPrior& prior,
             const PriorPool& pool,
             const Problem& p,
             std::size_t usable,
             ScratchVector<double>& reals,
             ScratchVector<std::uint64_t>& counts) {
    if (!pool.valid || usable == 0) return false;
    const double* const lg = log_counts();
    table_                 = lg;
    const std::uint64_t M  = std::max<std::uint64_t>(p.size.m, 1);
    const std::uint64_t N  = std::max<std::uint64_t>(p.size.n, 1);
    const std::uint64_t K  = std::max<std::uint64_t>(p.size.k, 1);
    b_                     = std::max<std::uint64_t>(p.batch, 1);
    u_                     = usable;
    u_shift_               = shift_of(u_);
    constexpr std::uint64_t kMostTiles = std::uint64_t{1} << 62;
    const std::uint64_t tm_most        = (M - 1) / pool.tile_m.front() + 1;
    const std::uint64_t tn_most        = (N - 1) / pool.tile_n.front() + 1;
    if (tm_most > kMostTiles / tn_most || tm_most * tn_most > kMostTiles / b_) return false;
    const std::size_t nm = pool.tile_m.size(), nn = pool.tile_n.size(), nd = pool.depth.size();
    const std::size_t nms = pool.m_side.size(), nns = pool.n_side.size(), ns = pool.size.size();
    reals.resize(3 * nm + 3 * nn + nd + nms + nns + 2 * ns);
    counts.resize(nm + nn + nms + nns + 2 * ns);
    double* r        = reals.data();
    std::uint64_t* c = counts.data();
    const auto take  = [](auto*& at, std::size_t count) {
      auto* const out = at;
      at += count;
      return out;
    };
    double* const ltm   = take(r, nm);
    double* const lfm   = take(r, nm);
    double* const lmtm  = take(r, nm);
    double* const ltn   = take(r, nn);
    double* const lfn   = take(r, nn);
    double* const lmtn  = take(r, nn);
    double* const lkf   = take(r, nd);
    double* const lbm   = take(r, nms);
    double* const lbn   = take(r, nns);
    double* const lslot = take(r, ns);
    double* const lsize = take(r, ns);
    std::uint64_t* const tm    = take(c, nm);
    std::uint64_t* const tn    = take(c, nn);
    std::uint64_t* const bm    = take(c, nms);
    std::uint64_t* const bn    = take(c, nns);
    std::uint64_t* const slots = take(c, ns);
    std::uint64_t* const shift = take(c, ns);
    floor_                     = std::log(1e-9);
    const double lM = log_count(lg, M), lN = log_count(lg, N), lK = log_count(lg, K);
    lb_   = log_count(lg, b_);
    lu_   = log_count(lg, u_);
    lmn1_ = std::log(static_cast<double>(M) * static_cast<double>(N) + 1.0);
    for (std::size_t i = 0; i < nm; ++i) {
      const std::uint64_t t = pool.tile_m[i];
      tm[i]                 = (M - 1) / t + 1;
      ltm[i]                = log_count(lg, tm[i]);
      lmtm[i]               = log_count(lg, t);
      lfm[i]                = lM - (ltm[i] + lmtm[i]);
    }
    for (std::size_t i = 0; i < nn; ++i) {
      const std::uint64_t t = pool.tile_n[i];
      tn[i]                 = (N - 1) / t + 1;
      ltn[i]                = log_count(lg, tn[i]);
      lmtn[i]               = log_count(lg, t);
      lfn[i]                = lN - (ltn[i] + lmtn[i]);
    }
    for (std::size_t i = 0; i < nd; ++i) {
      const std::uint64_t d = pool.depth[i];
      lkf[i] = std::max(lK - (log_count(lg, (K - 1) / d + 1) + log_count(lg, d)), floor_);
    }
    for (std::size_t i = 0; i < nms; ++i) {
      bm[i]  = (tm[pool.m_side[i].first] - 1) / pool.m_side[i].second + 1;
      lbm[i] = log_count(lg, bm[i]);
    }
    for (std::size_t i = 0; i < nns; ++i) {
      bn[i]  = (tn[pool.n_side[i].first] - 1) / pool.n_side[i].second + 1;
      lbn[i] = log_count(lg, bn[i]);
    }
    for (std::size_t i = 0; i < ns; ++i) {
      slots[i] = std::max<std::uint64_t>(u_ / pool.size[i], 1);
      shift[i] = shift_of(slots[i]);
      lslot[i] = log_count(lg, slots[i]);
      lsize[i] = log_count(lg, pool.size[i]);
    }
    key_ = pool.key.data();
    ltm_ = ltm, lfm_ = lfm, lmtm_ = lmtm, ltn_ = ltn, lfn_ = lfn, lmtn_ = lmtn, lkf_ = lkf;
    lbm_ = lbm, lbn_ = lbn, lslot_ = lslot, lsize_ = lsize;
    tm_ = tm, tn_ = tn, bm_ = bm, bn_ = bn, slots_ = slots, shift_ = shift;
    for (std::size_t f = 0; f < kTerms; ++f) w_[f] = prior.weights[f];
    return true;
  }

  // After start(): what operator() computes from a key's pair and side alone
  // (PriorPool), once per pair and per side of `pool`, into `values`, in
  // steps: groups_begin() returns how many pairs and sides there are, and
  // groups_next(n) computes up to n more, pairs first, and returns how many
  // are left. groups() computes them all.
  std::size_t groups_begin(const PriorPool& pool, ScratchVector<double>& values) {
    pairs_ = pool.pairs.data();
    sides_ = pool.sides.data();
    np_    = pool.pairs.size();
    ns_    = pool.sides.size();
    next_  = 0;
    values.resize(3 * np_ + 3 * ns_);
    pair_out_ = values.data();
    side_out_ = pair_out_ + 3 * np_;
    pair_     = pair_out_;
    side_     = side_out_;
    key_pair_ = pool.key_pair.data();
    key_side_ = pool.key_side.data();
    return np_ + ns_;
  }

  std::size_t groups_next(std::size_t count) {
    const std::size_t end = std::min(np_ + ns_, next_ + count);
    for (; next_ < end && next_ < np_; ++next_) {
      const std::size_t i       = next_;
      const std::size_t m       = pairs_[i].m, n = pairs_[i].n;
      const std::uint64_t tiles = tm_[m] * tn_[n] * b_;
      const std::uint64_t waves = ceil_div(tiles, u_, u_shift_);
      const double lt           = ltm_[m] + ltn_[n] + lb_;
      pair_out_[3 * i]          = w_[0] * std::max(lfm_[m] + lfn_[n], floor_) +
                         w_[1] * std::max(lt - log_count(table_, waves) - lu_, floor_);
      pair_out_[3 * i + 1] = w_[5] * (lmtm_[m] + lmtn_[n] - lmn1_);
      pair_out_[3 * i + 2] = lt;
    }
    for (; next_ < end; ++next_) {
      const std::size_t j            = next_ - np_;
      const PriorPool::Side& q       = sides_[j];
      const std::uint64_t clusters   = bm_[q.m_side] * bn_[q.n_side] * b_;
      const std::uint64_t slot_waves = ceil_div(clusters, slots_[q.size], shift_[q.size]);
      const double lc                = lbm_[q.m_side] + lbn_[q.n_side] + lb_;
      side_out_[3 * j] = w_[3] * std::max(pair_out_[3 * q.pair + 2] - lc - lsize_[q.size], floor_);
      side_out_[3 * j + 1] =
          w_[4] * std::max(lc - log_count(table_, slot_waves) - lslot_[q.size], floor_);
      side_out_[3 * j + 2] = w_[6] * lsize_[q.size];
    }
    return np_ + ns_ - next_;
  }

  void groups(const PriorPool& pool, ScratchVector<double>& values) {
    groups_next(groups_begin(pool, values));
  }

  // After groups(): operator() of `key`, the same operations on the same
  // values in the same order.
  double grouped(std::size_t key) const {
    const double* const p = pair_ + 3 * key_pair_[key];
    const double* const q = side_ + 3 * key_side_[key];
    return p[0] + w_[2] * lkf_[key_[key].depth] + q[0] + q[1] + p[1] + q[2];
  }

  // sum over f of weights[f] * term_f of `key`.
  double operator()(std::size_t key) const {
    const PriorPool::Key& q        = key_[key];
    const std::uint64_t tiles      = tm_[q.m] * tn_[q.n] * b_;
    const std::uint64_t clusters   = bm_[q.m_side] * bn_[q.n_side] * b_;
    const std::uint64_t waves      = ceil_div(tiles, u_, u_shift_);
    const std::uint64_t slot_waves = ceil_div(clusters, slots_[q.size], shift_[q.size]);
    const double lt                = ltm_[q.m] + ltn_[q.n] + lb_;
    const double lc                = lbm_[q.m_side] + lbn_[q.n_side] + lb_;
    return w_[0] * std::max(lfm_[q.m] + lfn_[q.n], floor_) +
           w_[1] * std::max(lt - log_count(table_, waves) - lu_, floor_) + w_[2] * lkf_[q.depth] +
           w_[3] * std::max(lt - lc - lsize_[q.size], floor_) +
           w_[4] * std::max(lc - log_count(table_, slot_waves) - lslot_[q.size], floor_) +
           w_[5] * (lmtm_[q.m] + lmtn_[q.n] - lmn1_) + w_[6] * lsize_[q.size];
  }

 private:
  static constexpr std::size_t kTerms = static_cast<std::size_t>(PriorFeature::Count);
  static_assert(kTerms == 7, "PriorTerms computes seven terms");
  const double* table_         = nullptr;
  const PriorPool::Key* key_   = nullptr;
  const double *ltm_ = nullptr, *lfm_ = nullptr, *lmtm_ = nullptr, *ltn_ = nullptr, *lfn_ = nullptr,
               *lmtn_ = nullptr, *lkf_ = nullptr, *lbm_ = nullptr, *lbn_ = nullptr,
               *lslot_ = nullptr, *lsize_ = nullptr;
  const std::uint64_t *tm_ = nullptr, *tn_ = nullptr, *bm_ = nullptr, *bn_ = nullptr,
                      *slots_ = nullptr, *shift_ = nullptr;
  const double *pair_ = nullptr, *side_ = nullptr;
  double *pair_out_ = nullptr, *side_out_ = nullptr;
  const std::uint32_t *key_pair_ = nullptr, *key_side_ = nullptr;
  const PriorPool::Pair* pairs_ = nullptr;
  const PriorPool::Side* sides_ = nullptr;
  std::size_t np_ = 0, ns_ = 0, next_ = 0;
  std::uint64_t b_ = 1, u_ = 1, u_shift_ = 0;
  double lb_ = 0.0, lu_ = 0.0, lmn1_ = 0.0, floor_ = 0.0;
  double w_[kTerms] = {};
};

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
// envelope_cascade_keys); `hardware` is the served hardware. `cut` holds the
// positions of the configs the pool's filter leaves out (ConfigFilter), each
// below configs.size() and possibly more than once; null or empty for none.
// `masked` marks per key the keys a by-cell filter leaves out with every
// config (ConfigFilter::by_cell): they take their part in the first pass's
// std(E), but the cascade never keeps them and they are never planned or
// scored; null for none.
// `first_pass` orders the cascade's candidates (FirstPassPrior); null for
// none.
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
                  const std::vector<std::size_t>* cut,
                  const unsigned char* masked,
                  const FirstPassPrior* first_pass,
                  const Output& out) {
  // The pool's arrays and, below, the cell's whitelist and tensors as copied
  // into the source's HotArena once its prepare() has made one, else in place.
  const HotArena* arena =
      source != nullptr ? source->hot_arena.load(std::memory_order_acquire) : nullptr;
  if (arena != nullptr && arena->keys != &keys) arena = nullptr;
  std::optional<PoolView> own_pool;
  const PoolView& pool = arena != nullptr ? arena->pool : own_pool.emplace(keys);
  const bool cutting   = cut != nullptr && !cut->empty();
#if TW_LEVER_MEMO
  const LaunchModel* const pool_launch = launch;
  {
    Scratch& sm      = scratch();
    Scratch::Memo& m = sm.memo;
    bool hit         = m.valid && !cutting && source != nullptr && prior == nullptr &&
               m.source == source && m.serial == source->serial && m.model == &model &&
               m.keys == &keys && m.launch == launch && m.cell == cell_index &&
               min_scored <= m.survivor_configs && m.epoch == sm.epoch &&
               sm.epoch < Scratch::kMaxEpoch && same_ranking_inputs(m, problem, hardware, context);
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
  // The configs left out, and the keys that hold one: such a key counts and
  // serves the configs it keeps, and is no candidate without one.
  std::uint32_t cut_epoch = 0;
  if (cutting) {
    cut_epoch = s.next_cut(n, nk);
    for (const std::size_t ci : *cut) {
      if (s.cut[ci] == cut_epoch) continue;
      s.cut[ci]             = cut_epoch;
      const std::size_t key = pool.key_of[ci];
      if (s.cut_key[key] != cut_epoch) {
        s.cut_key[key]  = cut_epoch;
        s.cut_kept[key] = pool.member_begin[key + 1] - pool.member_begin[key];
      }
      --s.cut_kept[key];
    }
  }
  const auto cut_config = [&](std::size_t ci) { return cutting && s.cut[ci] == cut_epoch; };
  const auto cut_in     = [&](std::size_t key) { return cutting && s.cut_key[key] == cut_epoch; };
  const auto live       = [&](std::size_t key) { return !cut_in(key) || s.cut_kept[key] != 0; };
  const auto size_of    = [&](std::size_t key) {
    const std::size_t configs_left =
        cut_in(key) ? s.cut_kept[key] : pool.member_begin[key + 1] - pool.member_begin[key];
    return masked == nullptr
               ? configs_left
               : configs_left & (std::size_t{0} - static_cast<std::size_t>(masked[key] == 0));
  };
  // The config a key is planned and scored with: its first left in.
  const auto first_of = [&](std::size_t key) {
    if (cut_in(key))
      for (std::size_t m = pool.member_begin[key]; m < pool.member_begin[key + 1]; ++m)
        if (!cut_config(pool.members[m])) return pool.members[m];
    return pool.first[key];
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
    if (f < 2 * epoch) f = 2 * epoch + (live(key) && rules(pool.shape[key]) ? 1 : 0);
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
      for (const std::uint32_t key : cache->plain)
        if (live(key)) f(key);
      return;
    }
    if (!listed_passing) {
      list_passing();
      listed_passing = true;
    }
    for (std::size_t i = 0; i < n_passing; ++i)
      if (live(passing[i])) f(passing[i]);
  };
  const auto add_feasible = [&](std::size_t key) {
    tier1.push_back(key);
    tier1_configs += size_of(key);
  };
  // Takes the keys without a config left in out of `tier` (as copied from a
  // cell cache's lists) and the configs left out out of `tier_configs`.
  const auto leave_out_cut = [&](ScratchVector<std::size_t>& tier, std::size_t& tier_configs) {
    if (!cutting) return;
    std::size_t at = 0;
    for (const std::size_t key : tier) {
      if (s.cut_key[key] == cut_epoch) {
        tier_configs -= pool.member_begin[key + 1] - pool.member_begin[key] - s.cut_kept[key];
        if (s.cut_kept[key] == 0) continue;
      }
      tier[at++] = key;
    }
    tier.resize(at);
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
        leave_out_cut(tier1, tier1_configs);
      } else if (plain_pass && hinted_tile && rules.only_kept_hinted_may_pass()) {
        tier1.assign(plain_and_kept().begin(), plain_and_kept().end());
        tier1_configs = cache->plain_configs + cache->kept_configs;
        leave_out_cut(tier1, tier1_configs);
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
  if (cache != nullptr && !cache->all_keys && (!tier1_is_whitelist || !tier2.empty())) {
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
  // What a first-pass prior reads of the pool: the source's, else built for
  // this ranking when first needed.
  std::optional<PriorPool> own_prior;
  const auto prior_pool_of = [&]() -> const PriorPool& {
    if (source != nullptr && source->has_prior) return source->prior;
    if (!own_prior) own_prior.emplace(prior_pool(configs, keys));
    return *own_prior;
  };
  const auto cascade_by = [&](ScratchVector<std::size_t>& candidates,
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
    const std::size_t nc = candidates.size();
    // Every candidate has a config, so the best `width` hold at least `width`
    // configs: then they alone are kept.
    const bool keep_width = before + width >= min_scored && nk <= 0xFFFFFFFFull;
    std::optional<PriorTerms> terms;
    const bool prior = first_pass != nullptr && terms.emplace().start(*first_pass,
                                                                      prior_pool_of(),
                                                                      problem,
                                                                      static_cast<std::size_t>(hw.N_eff),
                                                                      s.prior_reals,
                                                                      s.prior_counts);
    // The embedding terms in the order of the candidates as well.
    ScratchVector<float>& in_order = s.cascade_terms;
    in_order.resize(nc);
    const bool std_e  = prior && first_pass->scale_by == FirstPassPrior::Scale::StdE;
    double sum        = 0.0;
    std::size_t count = 0;
    const auto put    = [&](std::size_t i, std::size_t c, float v) {
      emb[c]      = v;
      in_order[i] = v;
    };
    if (cache != nullptr) {
      // Candidates of a tier that is not a whitelist are outside the cell's
      // own whitelist (stand-ins may be among them), so other_emb holds their
      // rows.
      // Every block of 16 rows that holds a candidate, at once; the
      // candidates are ascending.
      const std::size_t views = keys.views();
      alignas(64) float raw[16] = {};
      std::size_t block         = views;
      const auto terms_of       = [&](const BlockRows& rows,
                                std::size_t at,
                                std::size_t total,
                                float* out) {
        k.block_terms(&rows[at * 16 * e],
                      q_emb.data(),
                      std::min<std::size_t>(16, total - at * 16),
                      e,
                      w.temperature,
                      out);
      };
      // Outside the family region's kept rows, the first pass reads
      // other_emb or its int8 copy (FirstPassRows::Int8).
      const bool int8_rows   = !cache->other_emb8.empty();
      const auto first_terms = [&](std::size_t at, float* out) {
        if (int8_rows)
          k.block_terms8(&cache->other_emb8[at * 16 * e],
                         &cache->other_scale8[at * 16],
                         q_emb.data(),
                         std::min<std::size_t>(16, views - at * 16),
                         e,
                         w.temperature,
                         out);
        else
          terms_of(cache->other_emb, at, views, out);
      };
      if (!rules.family_region() || cache->kept_row.empty()) {
        for (std::size_t i = 0; i < nc;) {
          const std::size_t c = candidates[i];
          // A block whose 16 rows are the next 16 candidates.
          if (c % 16 == 0 && nc - i >= 16 && candidates[i + 15] == c + 15) {
            block = c / 16;
            first_terms(block, raw);
            std::memcpy(&emb[c], raw, sizeof raw);
            std::memcpy(&in_order[i], raw, sizeof raw);
            i += 16;
            continue;
          }
          if (c / 16 != block) {
            block = c / 16;
            first_terms(block, raw);
          }
          put(i, c, raw[c % 16]);
          ++i;
        }
      } else {
        float kept_raw[16]     = {};
        std::size_t kept_block = cache->kept_views;
        for (std::size_t i = 0; i < nc; ++i) {
          const std::size_t c   = candidates[i];
          const std::uint32_t r = cache->kept_row[c];
          if (r == kNoSlot) {
            if (c / 16 != block) {
              block = c / 16;
              terms_of(cache->other_emb, block, views, raw);
            }
            put(i, c, raw[c % 16]);
          } else {
            if (r / 16 != kept_block) {
              kept_block = r / 16;
              terms_of(cache->kept_emb, kept_block, cache->kept_views, kept_raw);
            }
            put(i, c, kept_raw[r % 16]);
          }
        }
      }
    } else {
      for (std::size_t i = 0; i < nc; ++i) {
        const std::size_t c   = candidates[i];
        const std::size_t key = item_key(c);
        cat.item(model, configs[keys.first[key]], keys.attributes(key), i_feat.data());
        item_embedding(
            k, cell, *weights, i_feat.data(), i_dim, norm.data(), h0.data(), i_emb.data());
        const float v = k.dot(q_emb.data(), i_emb.data(), e) / w.temperature;
        put(i, c, finite(v) ? v : -std::numeric_limits<float>::infinity());
      }
    }
    // Sigma's sum of the finite terms, in the order of the candidates.
    if (std_e) sum = k.finite_sum(in_order.data(), nc, &count);
    // The candidates are kept by their first-pass scores, computed in double
    // and rounded once, where a prior applies; else by their embedding
    // terms. The full score still reads `emb`.
    ScratchVector<std::uint32_t>& value = s.order_values;
    value.resize(nc);
    const ScratchVector<float>* kept_by = &emb;
    if (prior) {
      PriorTerms& term = *terms;
      // What the prior computes per pair and side of keys (PriorTerms::
      // groups_next) does not read the embedding terms; it is computed beside
      // sigma's sum of squares, whose additions wait on each other.
      std::size_t left = term.groups_begin(prior_pool_of(), s.prior_groups);
      double sigma     = 1.0;
      if (std_e) {
        const double mean      = count > 0 ? sum / static_cast<double>(count) : 0.0;
        const std::size_t step = left / (nc / 16 + 1) + 1;
        double squares         = 0.0;
        for (std::size_t at = 0; at < nc; at += 16) {
          for (std::size_t i = at; i < std::min(nc, at + 16); ++i)
            if (finite(in_order[i])) {
              const double d = in_order[i] - mean;
              squares += d * d;
            }
          if (left > 0) left = term.groups_next(step);
        }
        sigma = count > 0 ? std::sqrt(squares / static_cast<double>(count)) : 0.0;
      }
      if (left > 0) term.groups_next(left);
      ScratchVector<double>& sums = s.prior_sums;
      sums.resize(nc);
      for (std::size_t i = 0; i < nc; ++i) sums[i] = term.grouped(item_key(candidates[i]));
      const double factor = first_pass->scale * sigma;
      if (keep_width) {
        k.first_pass_values(in_order.data(), sums.data(), factor, nc, value.data());
      } else {
        ScratchVector<float>& stage1 = s.stage1;
        if (stage1.size() < nk) stage1.resize(nk);
        for (std::size_t i = 0; i < nc; ++i)
          stage1[candidates[i]] =
              finite(in_order[i])
                  ? static_cast<float>(static_cast<double>(in_order[i]) + factor * sums[i])
                  : in_order[i];
        kept_by = &stage1;
      }
    } else if (keep_width) {
      for (std::size_t i = 0; i < nc; ++i) value[i] = order_value(in_order[i]);
    }
    // Masked keys took their part in sigma above; the cascade keeps none.
    if (masked != nullptr) {
      if (keep_width) {
        for (std::size_t i = 0; i < nc; ++i)
          value[i] &= 0u - static_cast<std::uint32_t>(masked[item_key(candidates[i])] == 0);
      } else {
        ScratchVector<float>& by_masked = prior ? s.stage1 : emb;
        for (std::size_t i = 0; i < nc; ++i)
          if (masked[item_key(candidates[i])] != 0)
            by_masked[candidates[i]] = -std::numeric_limits<float>::infinity();
      }
    }
    const ScratchVector<float>& by = *kept_by;
    const auto better              = [&](std::size_t a, std::size_t b) {
      return by[a] > by[b] || (!(by[b] > by[a]) && a < b);
    };
    TILEWRIGHT_STAGE_LAP(Stage1);
    if (keep_width) {
      keep_largest(k, value, candidates, width, s);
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
  const auto rank_tier = [&](const ScratchVector<std::size_t>& given, std::size_t reuse_given) {
    // Masked keys are neither planned nor scored.
    const ScratchVector<std::size_t>* unmasked = &given;
    std::size_t reuse_from                     = reuse_given;
    if (masked != nullptr) {
      ScratchVector<std::size_t>& u = s.unmasked;
      u.clear();
      reuse_from = 0;
      for (std::size_t i = 0; i < given.size(); ++i) {
        if (masked[given[i]] != 0) continue;
        if (i < reuse_given) ++reuse_from;
        u.push_back(given[i]);
      }
      unmasked = &u;
    }
    const ScratchVector<std::size_t>& tier = *unmasked;
    ranked.clear();
    // The keys' scattered data is requested at once rather than as each key
    // is scored, and their plans asked for before any is scored.
    for (const std::size_t key : tier) {
      prefetch(&pool.first[key]);
      if (x_kernel != nullptr) prefetch(x_kernel + key * cat.inter_kernel_dim);
      if (cache != nullptr && !cache->other_rows.empty()) {
        const float* row = &cache->other_rows[keys.view(key) * e];
        for (std::size_t at = 0; at < e; at += 16) prefetch(row + at);
        prefetch(row + e - 1);
      }
    }
    for (const std::size_t key : tier) prefetch(&configs[pool.first[key]]);
    ScratchVector<LaunchPlan>& plans = s.plans;
    plans.assign(tier.size(), LaunchPlan{});
    if (launch != nullptr)
      for (std::size_t i = 0; i < tier.size(); ++i)
        plans[i] = launch->plan(configs[first_of(tier[i])], problem, context);
    TILEWRIGHT_STAGE_LAP(Launch);
    float emb_score[kBatch], inter[kBatch];
    for (std::size_t b0 = 0; b0 < tier.size(); b0 += kBatch) {
      const std::size_t nc = std::min(kBatch, tier.size() - b0);
      const bool batched   = nc >= kMinBatch;
      for (std::size_t c = 0; c < nc; ++c) {
        const std::size_t key = tier[b0 + c];
        const Config& cfg     = configs[first_of(key)];
        const std::int64_t* a = pool.attributes(key);
        if (b0 + c >= reuse_from) {
          // The cascade's term of an int8 row stands in for the fp32 one only
          // in the first pass.
          emb_score[c] = cache != nullptr && !cache->other_rows.empty()
                             ? k.dot(q_emb.data(), &cache->other_rows[keys.view(key) * e], e) /
                                   w.temperature
                             : emb[keys.view(key)];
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
      if (j == i + 1 && prior == nullptr && !cut_in(ranked[i])) {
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
            if (!cut_config(pool.members[m])) run.push_back(pool.members[m]);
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
  if (source != nullptr && prior == nullptr && tier1_is_whitelist && tier2.empty() && !degraded &&
      !cutting) {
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
  // Every member of a scored key that is left in is in `order`.
  results.resize(n);
  std::size_t pos = 0;
  for (std::size_t ci : order)
    results[pos++] = Result{ci, static_cast<double>(score[pool.key_of[ci]]), true};
  for (std::size_t j = 0; j < n; ++j)
    if (s.scored[pool.key_of[j]] != epoch || cut_config(j)) results[pos++] = Result{j, 0.0, false};
  TILEWRIGHT_STAGE_END(Results);
}

// (Config::index, position) of every config of `configs`, ascending; empty
// when the index of each config is its position.
std::vector<std::pair<std::size_t, std::size_t>> index_order(const std::vector<Config>& configs) {
  std::vector<std::pair<std::size_t, std::size_t>> order;
  std::size_t at = 0;
  while (at < configs.size() && configs[at].index == at) ++at;
  if (at == configs.size()) return order;
  order.reserve(configs.size());
  for (std::size_t i = 0; i < configs.size(); ++i) order.emplace_back(configs[i].index, i);
  std::sort(order.begin(), order.end());
  return order;
}

// The positions, in a pool of `n` configs whose index_order is `by_index`, of
// the configs whose index is one of `indices`, into `out`.
void cut_positions(const std::vector<std::size_t>& indices,
                   std::size_t n,
                   const std::vector<std::pair<std::size_t, std::size_t>>& by_index,
                   std::vector<std::size_t>& out) {
  out.clear();
  if (by_index.empty()) {
    for (const std::size_t i : indices)
      if (i < n) out.push_back(i);
    return;
  }
  for (const std::size_t i : indices)
    for (auto it = std::lower_bound(
             by_index.begin(), by_index.end(), std::make_pair(i, std::size_t{0}));
         it != by_index.end() && it->first == i;
         ++it)
      out.push_back(it->second);
}

// `keys` null: built from `configs`. `envelope_cascade` and `first_pass` as
// rank_in_cell. `filter` leaves configs out of the ranking (ConfigFilter);
// null for none.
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
               const ConfigFilter* filter,
               std::size_t envelope_cascade,
               const FirstPassPrior* first_pass,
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
  // The positions of the configs the filter leaves out of this ranking.
  const std::vector<std::size_t>* cut = nullptr;
  const unsigned char* masked         = nullptr;
  const bool by_cell                  = filter != nullptr && filter->by_cell();
  if (by_cell && source != nullptr) {
    if (ci < source->cut_keys.size() && !source->cut_keys[ci].empty()) masked = source->cut_keys[ci].data();
    if (ci < source->cut_partial.size() && !source->cut_partial[ci].empty()) cut = &source->cut_partial[ci];
  } else if (filter != nullptr && !by_cell) {
    Scratch& s = scratch();
    s.filtered.clear();
    filter->drop(problem, given, context, s.filtered);
    if (!s.filtered.empty()) {
      if (source != nullptr)
        cut_positions(s.filtered, n, source->by_index, s.filtered_at);
      else
        cut_positions(s.filtered, n, index_order(configs), s.filtered_at);
      if (!s.filtered_at.empty()) cut = &s.filtered_at;
    }
  }
  // Without a source, a by-cell filter's configs in the pool `k`: the keys
  // that lose every config are masked, the other configs cut.
  const auto cell_cut = [&](const PoolKeys& k) {
    if (!by_cell || source != nullptr) return;
    Scratch& s = scratch();
    s.filtered.clear();
    filter->cell_drops(model, cell, s.filtered);
    cut_positions(s.filtered, n, index_order(configs), s.filtered_at);
    std::sort(s.filtered_at.begin(), s.filtered_at.end());
    s.filtered_at.erase(std::unique(s.filtered_at.begin(), s.filtered_at.end()), s.filtered_at.end());
    const std::size_t nk = k.first.size();
    s.cell_count.assign(nk, 0);
    s.cell_mask.assign(nk, 0);
    s.cell_partial.clear();
    for (const std::size_t p : s.filtered_at) ++s.cell_count[k.key_of[p]];
    bool any = false;
    for (std::size_t key = 0; key < nk; ++key)
      if (s.cell_count[key] == k.member_begin[key + 1] - k.member_begin[key]) {
        s.cell_mask[key] = 1;
        any              = true;
      }
    for (const std::size_t p : s.filtered_at)
      if (s.cell_mask[k.key_of[p]] == 0) s.cell_partial.push_back(p);
    masked = any ? s.cell_mask.data() : nullptr;
    cut    = s.cell_partial.empty() ? nullptr : &s.cell_partial;
  };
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
    cell_cut(*keys);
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
                        cut,
                        masked,
                        first_pass,
                        out);
  }
  const PoolKeys built   = pool_keys(model, configs, launch);
  cell_cut(built);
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
               cut,
               masked,
               first_pass,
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
                             const ConfigFilter* filter,
                             std::size_t envelope_cascade    = 0,
                             const FirstPassPrior* first_pass = nullptr) {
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
            filter,
            envelope_cascade,
            first_pass,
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
                                 const ConfigFilter* filter,
                                 std::size_t envelope_cascade,
                                 const FirstPassPrior* first_pass) {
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
                   filter,
                   envelope_cascade,
                   first_pass);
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
                  filter,
                  envelope_cascade,
                  first_pass);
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

void check_first_pass_prior(const Model& model, const FirstPassPrior* prior) {
  std::string why;
  if (prior != nullptr && !first_pass_prior_fits(model, *prior, &why))
    throw std::invalid_argument("tilewright: the first-pass prior was fit for another model (" +
                                why + ")");
}

std::vector<double> first_pass_terms(const FirstPassPrior& prior,
                                     const std::vector<Config>& configs,
                                     const PoolKeys& keys,
                                     const Problem& problem,
                                     std::size_t usable) {
  const PriorPool pool = prior_pool(configs, keys);
  ScratchVector<double> reals, groups;
  ScratchVector<std::uint64_t> counts;
  PriorTerms terms;
  std::vector<double> out;
  if (!terms.start(prior, pool, problem, usable, reals, counts)) return out;
  terms.groups(pool, groups);
  out.reserve(keys.first.size());
  for (std::size_t key = 0; key < keys.first.size(); ++key) out.push_back(terms.grouped(key));
  return out;
}

std::vector<std::size_t> cascade_keeps(const std::vector<float>& by,
                                       const std::vector<std::size_t>& candidates,
                                       std::size_t width,
                                       const Kernels& k) {
  ScratchVector<std::uint32_t> value(candidates.size());
  for (std::size_t i = 0; i < candidates.size(); ++i) value[i] = order_value(by[candidates[i]]);
  ScratchVector<std::size_t> kept(candidates.begin(), candidates.end());
  keep_largest(k, value, kept, width, scratch());
  return std::vector<std::size_t>(kept.begin(), kept.end());
}

std::vector<double> first_pass_terms_per_key(const FirstPassPrior& prior,
                                             const std::vector<Config>& configs,
                                             const PoolKeys& keys,
                                             const Problem& problem,
                                             std::size_t usable) {
  const PriorPool pool = prior_pool(configs, keys);
  ScratchVector<double> reals;
  ScratchVector<std::uint64_t> counts;
  PriorTerms terms;
  std::vector<double> out;
  if (!terms.start(prior, pool, problem, usable, reals, counts)) return out;
  out.reserve(keys.first.size());
  for (std::size_t key = 0; key < keys.first.size(); ++key) out.push_back(terms(key));
  return out;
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
                  launch,
                  nullptr);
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
      if (options.first_pass_rows == FirstPassRows::Int8) detail::fill_int8_rows(*built, nv, e);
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
  detail::check_first_pass_prior(*model, options.first_pass_prior.get());
  const detail::FeatureCatalog& cat = *model->catalog;
  impl_                             = std::make_unique<Impl>();
  impl_->options                    = options;
  impl_->keys                       = detail::pool_keys(*model, configs, options.launch.get());
  if (options.filter) impl_->by_index = detail::index_order(configs);
  if (options.first_pass_prior) {
    impl_->prior     = detail::prior_pool(configs, impl_->keys);
    impl_->has_prior = true;
    if (detail::env_knobs().diag) {
      std::fprintf(stderr,
                   "[TILEWRIGHT_DIAG FIRST_PASS_PRIOR] keys=%zu valid=%d tiles=%zux%zu depths=%zu "
                   "cluster_sizes=%zu scale=%s*%g\n",
                   impl_->keys.first.size(),
                   impl_->prior.valid ? 1 : 0,
                   impl_->prior.tile_m.size(),
                   impl_->prior.tile_n.size(),
                   impl_->prior.depth.size(),
                   impl_->prior.size.size(),
                   options.first_pass_prior->scale_by == FirstPassPrior::Scale::StdE ? "std_e"
                                                                                     : "unit",
                   options.first_pass_prior->scale);
      std::fflush(stderr);
    }
  }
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
  if (options.filter && options.filter->by_cell()) {
    const detail::PoolKeys& k = impl_->keys;
    const std::size_t cells   = model->cells.size();
    impl_->cut_keys.assign(cells, {});
    impl_->cut_partial.assign(cells, {});
    std::vector<std::size_t> dropped, at, count(nk);
    for (std::size_t c = 0; c < cells; ++c) {
      dropped.clear();
      options.filter->cell_drops(*model, static_cast<int>(c), dropped);
      detail::cut_positions(dropped, impl_->configs.size(), impl_->by_index, at);
      if (at.empty()) continue;
      std::sort(at.begin(), at.end());
      at.erase(std::unique(at.begin(), at.end()), at.end());
      std::fill(count.begin(), count.end(), std::size_t{0});
      for (const std::size_t p : at) ++count[k.key_of[p]];
      std::vector<unsigned char> whole(nk, 0);
      bool any = false;
      for (std::size_t key = 0; key < nk; ++key)
        if (count[key] == k.member_begin[key + 1] - k.member_begin[key]) {
          whole[key] = 1;
          any        = true;
        }
      for (const std::size_t p : at)
        if (whole[k.key_of[p]] == 0) impl_->cut_partial[c].push_back(p);
      if (any) impl_->cut_keys[c] = std::move(whole);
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
                          impl_->options.filter.get(),
                          impl_->options.envelope_cascade_keys,
                          impl_->options.first_pass_prior.get());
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
                    impl_->options.filter.get(),
                    impl_->options.envelope_cascade_keys,
                    impl_->options.first_pass_prior.get(),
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
  return detail::rank_fitting(model,
                              problem,
                              hardware,
                              context,
                              configs,
                              min_scored,
                              tie_break,
                              prior,
                              nullptr,
                              nullptr,
                              0,
                              nullptr);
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
  detail::check_first_pass_prior(model, options.first_pass_prior.get());
  return detail::rank_fitting(model,
                              problem,
                              hardware,
                              context,
                              configs,
                              min_scored,
                              options.tie_break,
                              prior,
                              options.launch.get(),
                              options.filter.get(),
                              options.envelope_cascade_keys,
                              options.first_pass_prior.get());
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
          detail::v5_catalog().hash,
          detail::v4p_catalog().hash};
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

const char* prior_feature_name(PriorFeature feature) noexcept {
  switch (feature) {
    case PriorFeature::LogTileFit: return "log_tile_fit";
    case PriorFeature::LogTileWaveEfficiency: return "log_tile_wave_efficiency";
    case PriorFeature::LogKFit: return "log_k_fit";
    case PriorFeature::LogClusterFill: return "log_cluster_fill";
    case PriorFeature::LogClusterWaveEfficiency: return "log_cluster_wave_efficiency";
    case PriorFeature::LogTileAreaOverMn: return "log_tile_area_over_mn";
    case PriorFeature::LogClusterSize: return "log_cluster_size";
    case PriorFeature::Count: break;
  }
  return "";
}

namespace {

bool parse_real(const std::string& s, double* out) {
  if (s.empty()) return false;
  char* end      = nullptr;
  const double v = std::strtod(s.c_str(), &end);
  if (end != s.c_str() + s.size() || !detail::finite(v)) return false;
  *out = v;
  return true;
}

bool parse_count(const std::string& s, std::uint64_t* out) {
  if (s.empty() || s.size() > 20 || s.find_first_not_of("0123456789") != std::string::npos)
    return false;
  std::uint64_t v = 0;
  for (const char c : s) {
    const std::uint64_t digit = static_cast<std::uint64_t>(c - '0');
    if (v > (~std::uint64_t{0} - digit) / 10) return false;
    v = v * 10 + digit;
  }
  *out = v;
  return true;
}

}  // namespace

std::shared_ptr<const FirstPassPrior> parse_first_pass_prior(const std::string& text,
                                                             std::string* error) {
  constexpr std::size_t kTerms = static_cast<std::size_t>(PriorFeature::Count);
  std::size_t number           = 0;
  const auto fail              = [&](const std::string& why) {
    if (error != nullptr) *error = "line " + std::to_string(number) + ": " + why;
    return std::shared_ptr<const FirstPassPrior>();
  };
  auto prior        = std::make_shared<FirstPassPrior>();
  bool versioned    = false;
  bool weighted     = false;
  bool seen[kTerms] = {};
  std::vector<std::string> once;
  std::istringstream in(text);
  std::string line;
  while (std::getline(in, line)) {
    ++number;
    std::istringstream words(line);
    std::vector<std::string> f;
    for (std::string w; words >> w;) f.push_back(w);
    if (f.empty() || f[0][0] == '#') continue;
    if (!versioned) {
      if (f.size() != 2 || f[0] != "tilewright_first_pass_prior")
        return fail("the first line is not `tilewright_first_pass_prior 1`");
      if (f[1] != "1") return fail("format version " + f[1] + " is not 1");
      versioned = true;
      continue;
    }
    if (f[0] == "weight") {
      if (f.size() != 3) return fail("not `weight <feature> <value>`");
      std::size_t t = 0;
      while (t < kTerms && f[1] != prior_feature_name(static_cast<PriorFeature>(t))) ++t;
      if (t == kTerms) return fail("unknown feature " + f[1]);
      if (seen[t]) return fail("a second weight of " + f[1]);
      if (!parse_real(f[2], &prior->weights[t])) return fail("weight " + f[2] + " is not a finite number");
      seen[t]  = true;
      weighted = true;
      continue;
    }
    if (std::find(once.begin(), once.end(), f[0]) != once.end()) return fail("a second " + f[0]);
    once.push_back(f[0]);
    if (f[0] == "scale") {
      if (f.size() != 3 || (f[1] != "std_e" && f[1] != "unit"))
        return fail("not `scale std_e <value>` or `scale unit <value>`");
      prior->scale_by = f[1] == "std_e" ? FirstPassPrior::Scale::StdE : FirstPassPrior::Scale::Unit;
      if (!parse_real(f[2], &prior->scale)) return fail("scale " + f[2] + " is not a finite number");
    } else if (f[0] == "catalog" || f[0] == "training_data") {
      if (f.size() != 2) return fail("not `" + f[0] + " <hash>`");
      (f[0] == "catalog" ? prior->catalog : prior->training_data) = f[1];
    } else if (f[0] == "spec_hash" || f[0] == "trained_keys") {
      std::uint64_t v = 0;
      if (f.size() != 2 || !parse_count(f[1], &v)) return fail("not `" + f[0] + " <decimal>`");
      if (f[0] == "spec_hash")
        prior->spec_hash = v;
      else
        prior->trained_keys = static_cast<std::size_t>(v);
    } else {
      return fail("unknown field " + f[0]);
    }
  }
  if (!versioned) return fail("no `tilewright_first_pass_prior 1` line");
  if (!weighted) return fail("no weight");
  return prior;
}

std::shared_ptr<const FirstPassPrior> load_first_pass_prior(const std::string& path,
                                                            std::string* error) noexcept {
  try {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream text;
    if (in) text << in.rdbuf();
    if (!in || in.bad()) {
      if (error != nullptr) *error = "cannot read " + path;
      return nullptr;
    }
    std::string why;
    auto prior = parse_first_pass_prior(text.str(), &why);
    if (!prior && error != nullptr) *error = path + " " + why;
    return prior;
  } catch (...) {
    if (error != nullptr) *error = "cannot read " + path;
    return nullptr;
  }
}

bool first_pass_prior_fits(const Model& model, const FirstPassPrior& prior, std::string* why) {
  const auto differs = [&](const std::string& field, const std::string& own, const std::string& model_value) {
    if (why != nullptr) *why = field + " " + own + ", the model's " + model_value;
    return false;
  };
  const std::string catalog = model.feature_hash;
  if (!prior.catalog.empty() && prior.catalog != catalog)
    return differs("catalog", prior.catalog, catalog);
  if (prior.spec_hash != 0 && prior.spec_hash != model.feature_spec_hash)
    return differs("spec_hash", std::to_string(prior.spec_hash), std::to_string(model.feature_spec_hash));
  if (prior.trained_keys != 0 && prior.trained_keys != model.trained_keys.size())
    return differs("trained_keys",
                   std::to_string(prior.trained_keys),
                   std::to_string(model.trained_keys.size()));
  if (!prior.training_data.empty() && prior.training_data != model.provenance.training_data_hash)
    return differs("training_data", prior.training_data, model.provenance.training_data_hash);
  return true;
}

std::vector<double> prior_terms(const Problem& problem, const Config& config, std::size_t usable_cus) {
  const auto log_of = [](double ratio) { return std::log(std::max(ratio, 1e-9)); };
  const std::uint64_t M  = std::max<std::uint64_t>(problem.size.m, 1);
  const std::uint64_t N  = std::max<std::uint64_t>(problem.size.n, 1);
  const std::uint64_t K  = std::max<std::uint64_t>(problem.size.k, 1);
  const std::uint64_t B  = std::max<std::uint64_t>(problem.batch, 1);
  const std::uint64_t U  = std::max<std::uint64_t>(usable_cus, 1);
  const std::uint64_t mm = std::max<std::uint64_t>(config.mt.m, 1);
  const std::uint64_t mn = std::max<std::uint64_t>(config.mt.n, 1);
  const std::uint64_t d  = std::max<std::uint64_t>(config.mt.k, 1);
  const std::uint64_t cx = detail::side_of(config, "cluster_dim_x");
  const std::uint64_t cy = detail::side_of(config, "cluster_dim_y");
  const std::uint64_t tm = (M - 1) / mm + 1, tn = (N - 1) / mn + 1, tiles = tm * tn * B;
  const std::uint64_t size = cx * cy, clusters = ((tm - 1) / cx + 1) * ((tn - 1) / cy + 1) * B;
  const std::uint64_t slots = std::max<std::uint64_t>(U / size, 1);
  const auto db             = [](std::uint64_t v) { return static_cast<double>(v); };
  return {log_of((db(M) / (db(tm) * db(mm))) * (db(N) / (db(tn) * db(mn)))),
          log_of(db(tiles) / (std::ceil(db(tiles) / db(U)) * db(U))),
          log_of(db(K) / (db((K - 1) / d + 1) * db(d))),
          log_of(db(tiles) / (db(clusters) * db(size))),
          log_of(db(clusters) / (std::ceil(db(clusters) / db(slots)) * db(slots))),
          std::log(db(mm) * db(mn)) - std::log(db(M) * db(N) + 1.0),
          std::log(db(size))};
}


namespace {

bool parse_hash64(const std::string& s, std::uint64_t* out) {
  if (s.size() != 16 || s.find_first_not_of("0123456789abcdef") != std::string::npos) return false;
  std::uint64_t v = 0;
  for (const char c : s) v = v << 4 | static_cast<std::uint64_t>(c <= '9' ? c - '0' : c - 'a' + 10);
  *out = v;
  return true;
}

// The cell veto's filter: per model cell, the Config::index of the configs it
// leaves out, ascending.
class CellVetoFilter final : public ConfigFilter {
 public:
  CellVetoFilter(ModelPtr model, std::vector<std::vector<std::size_t>> drops)
      : model_(std::move(model)), drops_(std::move(drops)) {}

  void drop(const Problem& problem,
            const Hardware&,
            const ExecutionContext&,
            std::vector<std::size_t>& dropped) const override {
    append(detail::route_cell(*model_, problem), dropped);
  }
  bool by_cell() const override { return true; }
  void cell_drops(const Model& model, int cell, std::vector<std::size_t>& dropped) const override {
    if (&model == model_.get()) append(cell, dropped);
  }

 private:
  void append(int cell, std::vector<std::size_t>& dropped) const {
    if (cell < 0 || static_cast<std::size_t>(cell) >= drops_.size()) return;
    const std::vector<std::size_t>& d = drops_[static_cast<std::size_t>(cell)];
    dropped.insert(dropped.end(), d.begin(), d.end());
  }

  ModelPtr model_;
  std::vector<std::vector<std::size_t>> drops_;
};

}  // namespace

std::shared_ptr<const CellVeto> parse_cell_veto(const std::string& text, std::string* error) {
  std::size_t number = 0;
  const auto fail    = [&](const std::string& why) {
    if (error != nullptr) *error = "line " + std::to_string(number) + ": " + why;
    return std::shared_ptr<const CellVeto>();
  };
  auto veto      = std::make_shared<CellVeto>();
  bool versioned = false;
  std::vector<std::string> once, labels;
  std::istringstream in(text);
  std::string line;
  while (std::getline(in, line)) {
    ++number;
    std::istringstream words(line);
    std::vector<std::string> f;
    for (std::string w; words >> w;) f.push_back(w);
    if (f.empty() || f[0][0] == '#') continue;
    if (!versioned) {
      if (f.size() != 2 || f[0] != "tilewright_cell_veto")
        return fail("the first line is not `tilewright_cell_veto 1`");
      if (f[1] != "1") return fail("format version " + f[1] + " is not 1");
      versioned = true;
      continue;
    }
    if (f[0] == "cell") {
      if (f.size() < 3) return fail("not `cell <label> <hash> ...`");
      if (std::find(labels.begin(), labels.end(), f[1]) != labels.end())
        return fail("a second line of cell " + f[1]);
      labels.push_back(f[1]);
      std::vector<std::uint64_t> hashes;
      for (std::size_t i = 2; i < f.size(); ++i) {
        std::uint64_t h = 0;
        if (!parse_hash64(f[i], &h)) return fail("view-key hash " + f[i] + " is not 16 lowercase hex digits");
        hashes.push_back(h);
      }
      std::sort(hashes.begin(), hashes.end());
      hashes.erase(std::unique(hashes.begin(), hashes.end()), hashes.end());
      veto->cells.emplace_back(f[1], std::move(hashes));
      continue;
    }
    if (std::find(once.begin(), once.end(), f[0]) != once.end()) return fail("a second " + f[0]);
    once.push_back(f[0]);
    if (f[0] == "catalog" || f[0] == "training_data") {
      if (f.size() != 2) return fail("not `" + f[0] + " <hash>`");
      (f[0] == "catalog" ? veto->catalog : veto->training_data) = f[1];
    } else if (f[0] == "spec_hash" || f[0] == "trained_keys") {
      std::uint64_t v = 0;
      if (f.size() != 2 || !parse_count(f[1], &v)) return fail("not `" + f[0] + " <decimal>`");
      if (f[0] == "spec_hash")
        veto->spec_hash = v;
      else
        veto->trained_keys = static_cast<std::size_t>(v);
    } else {
      return fail("unknown field " + f[0]);
    }
  }
  if (!versioned) return fail("no `tilewright_cell_veto 1` line");
  return veto;
}

std::shared_ptr<const CellVeto> load_cell_veto(const std::string& path, std::string* error) noexcept {
  try {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream text;
    if (in) text << in.rdbuf();
    if (!in || in.bad()) {
      if (error != nullptr) *error = "cannot read " + path;
      return nullptr;
    }
    std::string why;
    auto veto = parse_cell_veto(text.str(), &why);
    if (!veto && error != nullptr) *error = path + " " + why;
    return veto;
  } catch (...) {
    if (error != nullptr) *error = "cannot read " + path;
    return nullptr;
  }
}

bool cell_veto_fits(const Model& model, const CellVeto& veto, std::string* why) {
  const auto differs = [&](const std::string& field, const std::string& own, const std::string& model_value) {
    if (why != nullptr) *why = field + " " + own + ", the model's " + model_value;
    return false;
  };
  if (!veto.catalog.empty() && veto.catalog != model.feature_hash)
    return differs("catalog", veto.catalog, model.feature_hash);
  if (veto.spec_hash != 0 && veto.spec_hash != model.feature_spec_hash)
    return differs("spec_hash", std::to_string(veto.spec_hash), std::to_string(model.feature_spec_hash));
  if (veto.trained_keys != 0 && veto.trained_keys != model.trained_keys.size())
    return differs("trained_keys",
                   std::to_string(veto.trained_keys),
                   std::to_string(model.trained_keys.size()));
  if (!veto.training_data.empty() && veto.training_data != model.provenance.training_data_hash)
    return differs("training_data", veto.training_data, model.provenance.training_data_hash);
  for (const auto& cell : veto.cells) {
    bool found = false;
    for (const detail::Cell& c : model.cells) found = found || c.label == cell.first;
    if (!found) {
      if (why != nullptr) *why = "cell " + cell.first + ", which the model does not have";
      return false;
    }
  }
  return true;
}

std::shared_ptr<const ConfigFilter> cell_veto_filter(ModelPtr model,
                                                     std::shared_ptr<const CellVeto> veto,
                                                     const std::vector<Config>& configs) {
  if (!model || !veto) throw std::invalid_argument("tilewright::cell_veto_filter needs a model and a veto");
  std::string why;
  if (!cell_veto_fits(*model, *veto, &why))
    throw std::invalid_argument("tilewright: the cell veto does not fit the model: " + why);
  if (model->format_version < 3)
    throw std::invalid_argument("tilewright: a cell veto names view keys, which MLREC_v2 models lack");
  detail::check_attributes(configs);
  const detail::FeatureCatalog& cat = *model->catalog;
  const detail::PoolKeys keys       = detail::pool_keys(*model, configs, nullptr);
  std::vector<std::pair<std::uint64_t, std::size_t>> by_hash;
  by_hash.reserve(keys.first.size());
  std::uint64_t view_key[detail::kMaxViewKeySize];
  for (std::size_t key = 0; key < keys.first.size(); ++key) {
    cat.view_key(*model, configs[keys.first[key]], keys.attributes(key), view_key);
    by_hash.emplace_back(detail::view_key_hash(view_key, model->view_key_size), key);
  }
  std::sort(by_hash.begin(), by_hash.end());
  std::vector<std::vector<std::size_t>> drops(model->cells.size());
  for (const auto& cell : veto->cells) {
    std::size_t c = 0;
    while (c < model->cells.size() && model->cells[c].label != cell.first) ++c;
    std::vector<std::size_t>& d = drops[c];
    for (const std::uint64_t h : cell.second)
      for (auto it = std::lower_bound(by_hash.begin(), by_hash.end(), std::make_pair(h, std::size_t{0}));
           it != by_hash.end() && it->first == h;
           ++it)
        for (std::size_t m = keys.member_begin[it->second]; m < keys.member_begin[it->second + 1]; ++m)
          d.push_back(configs[keys.members[m]].index);
    std::sort(d.begin(), d.end());
    d.erase(std::unique(d.begin(), d.end()), d.end());
  }
  return std::make_shared<const CellVetoFilter>(std::move(model), std::move(drops));
}

}  // namespace tilewright
