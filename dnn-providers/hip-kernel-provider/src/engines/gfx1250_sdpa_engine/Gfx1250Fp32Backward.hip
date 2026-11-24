// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "Fp32BackwardLaunch.hpp"

#include <hip/hip_runtime.h>
#include <limits>

namespace hip_kernel_provider::gfx1250_sdpa_engine::fp32_backward
{
namespace
{
constexpr int LANES = 32;
constexpr int THREADS = 128;
constexpr int WAVES = THREADS / LANES;
constexpr int REGISTER_COLUMNS = 128;
constexpr int64_t MAX_OFFSET = std::numeric_limits<int64_t>::max();
constexpr int64_t MAX_FLOAT_OFFSET = MAX_OFFSET / sizeof(float);
constexpr int64_t MAX_WINDOW = INT64_C(1) << 33;

struct Range
{
    int begin, end;
};

__device__ int clip(int64_t i, int length)
{
    return i <= 0 ? 0 : i >= length ? length : static_cast<int>(i);
}

// The graph's left bound counts the diagonal, unlike a FlashAttention window.
// Clamp the bound before doing arithmetic: positions and lengths fit in int.
__device__ Range visibleKeys(const Problem& p, int query, int nq, int nk)
{
    const int64_t diag = static_cast<int64_t>(query) + (p.bottomRight ? nk - nq : 0);
    return {p.left < 0 ? 0 : clip(diag - min(p.left, MAX_WINDOW) + 1, nk),
            p.right < 0 ? nk : clip(diag + min(p.right, MAX_WINDOW) + 1, nk)};
}

__device__ Range visibleQueries(const Problem& p, int key, int nq, int nk)
{
    const int64_t diag = static_cast<int64_t>(key) - (p.bottomRight ? nk - nq : 0);
    return {p.right < 0 ? 0 : clip(diag - min(p.right, MAX_WINDOW), nq),
            p.left < 0 ? nq : clip(diag + min(p.left, MAX_WINDOW), nq)};
}

__device__ bool queryRole(Role role)
{
    return role != K && role != V && role != DK && role != DV;
}

struct Slot
{
    int64_t origin;
    int capacity;
};

__device__ int64_t readOffset(const void* ptr, int64_t index, bool wide)
{
    return wide ? static_cast<const int64_t*>(ptr)[index]
                : static_cast<const int32_t*>(ptr)[index];
}

__device__ Slot slot(const Problem& p, const Buffers& t, Role role, int batch)
{
    const auto& view = p.views[role];
    const bool query = queryRole(role);
    const int maximum = query ? p.sq : p.sk;
    if(t.offsets[role] == nullptr)
        return {batch * view.stride[0], maximum};

    const int64_t entry = batch * view.offsetStride;
    const int64_t start = readOffset(t.offsets[role], entry, view.offset64);
    const int64_t multiplier = view.offsetMultiplier;
    const int64_t pitch = view.stride[2];
    if(start < 0 || multiplier < 1 || pitch < 1 || start > MAX_OFFSET / multiplier)
        return {0, 0};
    const int64_t origin = start * multiplier;
    if(origin % pitch != 0)
        return {0, 0};
    const int heads = role == K || role == DK ? p.keyHeads
                      : role == V || role == DV ? p.valueHeads
                                                : p.heads;
    const int width = role == Q || role == K || role == DQ || role == DK ? p.dqk
                      : role == LSE                                     ? 1
                                                                        : p.dv;
    // The plan checks the tensor spans and index-table strides, but a
    // device-supplied origin is not part of the tensor span. The caller
    // still owns allocation and aliasing guarantees for ragged storage.
    const int64_t tail = (heads - 1) * view.stride[1] + (width - 1) * view.stride[3];
    const auto address = reinterpret_cast<uintptr_t>(t.data[role]);
    const auto addressLimit = (std::numeric_limits<uintptr_t>::max() - address) / sizeof(float);
    const int64_t limit = min(MAX_FLOAT_OFFSET, static_cast<int64_t>(addressLimit));
    if(tail > limit || origin > limit - tail)
        return {0, 0};
    const int representable = clip((limit - tail - origin) / pitch + 1, maximum);

    // Explicit lengths permit disjoint slots in any order (RFC 0014), and
    // only the origin entry is defined. In compact form, the next entry is
    // the exclusive end and defines the length of this particular slot.
    if(query ? t.qLengths != nullptr : t.kvLengths != nullptr)
        return {origin, representable};
    const int64_t stop = readOffset(t.offsets[role], entry + view.offsetStride, view.offset64);
    if(stop < start || stop > MAX_OFFSET / multiplier)
        return {0, 0};
    const int64_t extent = (stop - start) * multiplier;
    return {origin, extent % pitch == 0 ? clip(extent / pitch, representable) : 0};
}

struct Batch
{
    Slot slots[BIAS];
    int nq, nk;
};

__device__ int validLength(const int32_t* lengths, int64_t stride, int batch, int maximum)
{
    const int length = lengths != nullptr ? lengths[batch * stride] : maximum;
    return length >= 0 && length <= maximum ? length : 0;
}

__device__ Batch batchGeometry(const Problem& p, const Buffers& t, int b)
{
    Batch g;
    g.nq = validLength(t.qLengths, p.qLengthStride, b, p.sq);
    g.nk = validLength(t.kvLengths, p.kvLengthStride, b, p.sk);
    // A compact side can derive its length from any packed role. Check each
    // independently so a shorter or invalid table never becomes an address.
    #pragma unroll
    for(unsigned r = Q; r < BIAS; ++r)
    {
        const auto role = static_cast<Role>(r);
        g.slots[r] = slot(p, t, role, b);
        if(queryRole(role))
            g.nq = t.qLengths != nullptr && g.nq > g.slots[r].capacity
                       ? 0
                       : min(g.nq, g.slots[r].capacity);
        else
            g.nk = t.kvLengths != nullptr && g.nk > g.slots[r].capacity
                       ? 0
                       : min(g.nk, g.slots[r].capacity);
    }
    return g;
}

__device__ int64_t rowOffset(const Problem& p, const Batch& g, Role r, int h, int s)
{
    const auto& stride = p.views[r].stride;
    return g.slots[r].origin + h * stride[1] + s * stride[2];
}

__device__ int64_t scoreOffset(const View& v, int b, int h, int i, int j)
{
    return b * v.stride[0] + h * v.stride[1] + i * v.stride[2] + j * v.stride[3];
}

__device__ float laneSum(float x)
{
    #pragma unroll
    for(int shift = LANES / 2; shift != 0; shift /= 2)
        x += __shfl_xor(x, shift, LANES);
    return __shfl(x, 0, LANES);
}

struct InputRow
{
    const float* data;
    int64_t stride;
};

__device__ InputRow inputRow(const Problem& p,
                             const Buffers& t,
                             const Batch& g,
                             Role r,
                             int h,
                             int s)
{
    return {t.data[r] + rowOffset(p, g, r, h, s), p.views[r].stride[3]};
}

__device__ float dot(InputRow a, InputRow b, int width, int lane)
{
    float sum = 0.0F;
    for(int64_t d = lane; d < width; d += LANES)
        sum = fmaf(a.data[d * a.stride], b.data[d * b.stride], sum);
    return laneSum(sum);
}

// Keep the common widths in registers. The unique row owner also uses its
// own output for wider tails, without a workspace or repeating any score dot
// product per feature. Dense inactive rows use the same zero/store path.
struct Accumulator
{
    float* data;
    int64_t stride;
    int width;
    float accum[REGISTER_COLUMNS / LANES]{};

    __device__ void begin(int lane)
    {
        for(int64_t d = REGISTER_COLUMNS + lane; d < width; d += LANES)
            data[d * stride] = 0.0F;
    }

    __device__ void add(float weight, InputRow row, int lane)
    {
        #pragma unroll
        for(int c = 0; c < REGISTER_COLUMNS / LANES; ++c)
        {
            const int d = c * LANES + lane;
            if(d < width)
                accum[c] = fmaf(weight, row.data[d * row.stride], accum[c]);
        }
        for(int64_t d = REGISTER_COLUMNS + lane; d < width; d += LANES)
        {
            auto& out = data[d * stride];
            out = fmaf(weight, row.data[d * row.stride], out);
        }
    }

    __device__ void store(int lane)
    {
        #pragma unroll
        for(int c = 0; c < REGISTER_COLUMNS / LANES; ++c)
        {
            const int d = c * LANES + lane;
            if(d < width)
                data[d * stride] = accum[c];
        }
    }
};

struct PhiloxWords
{
    uint32_t word[4];
};

__device__ PhiloxWords philox(uint64_t seed, uint64_t counter)
{
    uint32_t k0 = static_cast<uint32_t>(seed), k1 = static_cast<uint32_t>(seed >> 32);
    PhiloxWords c{{static_cast<uint32_t>(counter), static_cast<uint32_t>(counter >> 32), 0, 0}};
    #pragma unroll
    for(int round = 0; round < 10; ++round)
    {
        const uint64_t x = UINT64_C(0xD2511F53) * c.word[0];
        const uint64_t y = UINT64_C(0xCD9E8D57) * c.word[2];
        c = {{static_cast<uint32_t>(y >> 32) ^ c.word[1] ^ k0,
              static_cast<uint32_t>(y),
              static_cast<uint32_t>(x >> 32) ^ c.word[3] ^ k1,
              static_cast<uint32_t>(x)}};
        k0 += 0x9E3779B9U;
        k1 += 0xBB67AE85U;
    }
    return c;
}

struct Scalars
{
    float scale, dropoutScale, dropoutInv;
    int32_t threshold = 0;
    uint64_t seed = 0, offset = 0;
};

__device__ uint64_t integerScalar(const void* ptr, uint64_t value, bool narrow)
{
    return ptr == nullptr ? value
           : narrow       ? static_cast<uint64_t>(*static_cast<const int32_t*>(ptr))
                          : *static_cast<const uint64_t*>(ptr);
}

__device__ Scalars scalars(const Problem& p, const Buffers& t)
{
    Scalars s{t.scale ? *t.scale : p.scale, 1.0F, 1.0F};
    if(t.data[MASK] != nullptr)
    {
        s.dropoutScale = t.dropoutScale ? *t.dropoutScale : p.dropoutScale;
        s.dropoutInv = t.dropoutScaleInv ? *t.dropoutScaleInv : p.dropoutScaleInv;
    }
    else if(p.dropoutProbability > 0.0F)
    {
        s.dropoutScale = 1.0F / (1.0F - p.dropoutProbability);
        s.seed = integerScalar(t.seed, p.seed, p.seed32);
        s.offset = integerScalar(t.offset, p.offset, p.offset32);
        s.threshold = static_cast<int32_t>((p.dropoutProbability - 0.5F) * 4294967296.0F);
    }
    return s;
}

struct MaskDraw
{
    uint64_t counter = 0;
    bool drawn = false;
    PhiloxWords words{};

    __device__ float at(const Problem& p,
                        const Buffers& t,
                        const Scalars& s,
                        int b,
                        int h,
                        int i,
                        int j,
                        int lane)
    {
        float mask = 1.0F;
        if(lane == 0)
        {
            if(t.data[MASK] != nullptr)
                mask = t.data[MASK][scoreOffset(p.views[MASK], b, h, i, j)];
            else if(p.dropoutProbability > 0.0F)
            {
                // Plane and row stride use the declared maxima, not the
                // lengths or physical token positions of a ragged sequence.
                const uint64_t row = (static_cast<uint64_t>(b) * p.heads + h) * p.sq + i;
                const uint64_t next = s.offset + row * ((static_cast<uint64_t>(p.sk) + 3) / 4)
                                      + j / 4;
                if(!drawn || next != counter)
                {
                    counter = next;
                    drawn = true;
                    words = philox(s.seed, next);
                }
                mask = static_cast<int32_t>(words.word[j % 4]) > s.threshold ? 1.0F : 0.0F;
            }
        }
        return __shfl(mask, 0, LANES);
    }
};

__device__ float alibiSlope(const Problem& p, int h)
{
    if(!p.alibi)
        return 0.0F;
    const int power = 1 << (31 - __clz(static_cast<unsigned>(p.heads)));
    const float exponent = h < power ? -8.0F * static_cast<float>(h + 1)
                                      : -4.0F * static_cast<float>(2LL * (h - power) + 1);
    return exp2f(exponent / static_cast<float>(power));
}

__device__ float savedLse(const Problem& p, const Buffers& t, const Batch& g, int h, int i)
{
    return t.data[LSE][rowOffset(p, g, LSE, h, i)];
}

__device__ float computeDelta(const Problem& p,
                              const Buffers& t,
                              const Batch& g,
                              const Scalars& s,
                              int h,
                              int i,
                              InputRow dout,
                              int lane)
{
    const float d = dot(dout, inputRow(p, t, g, O, h, i), p.dv, lane);
    // Philox uses the undivided Delta: dS = P * (keep * s * dP - Delta).
    return t.data[MASK] != nullptr ? d * s.dropoutInv : d;
}

__device__ uint64_t queryIndex(const Problem& p, int b, int h, int i)
{
    return (static_cast<uint64_t>(b) * p.heads + h) * p.sq + i;
}

__device__ float rowDelta(const Problem& p,
                          const Buffers& t,
                          const Batch& g,
                          const Scalars& s,
                          int b,
                          int h,
                          int i,
                          InputRow dout,
                          int lane)
{
    return t.rowDelta ? t.rowDelta[queryIndex(p, b, h, i)]
                      : computeDelta(p, t, g, s, h, i, dout, lane);
}

struct ScoreGrad
{
    float ds = 0.0F;
    float keptP = 0.0F;
    bool live = false;
    bool kept = false;
};

// Shared score reconstruction. A structurally absent score never reads a QK
// or dO.V dot and never multiplies a masked lane by zero. A *live* score does
// not sanitize NaNs/infinities in input data, saved stats or runtime scales.
// NeedDs=false is used when the V grouping differs: dV needs neither dP nor D.
template <bool NeedDs, bool NeedDv>
__device__ ScoreGrad scoreGrad(const Problem& p,
                               const Buffers& t,
                               const Scalars& s,
                               InputRow q,
                               InputRow k,
                               InputRow dout,
                               InputRow v,
                               float lse,
                               float d,
                               float slope,
                               int b,
                               int h,
                               int i,
                               int j,
                               MaskDraw& draw,
                               int lane)
{
    const float bias = t.data[BIAS] ? t.data[BIAS][scoreOffset(p.views[BIAS], b, h, i, j)] : 0.0F;
    if(bias == -INFINITY)
        return {};
    const float score = (dot(q, k, p.dqk, lane) * s.scale + bias)
                        + static_cast<float>(j - i) * slope;
    const float prob = expf(score - lse);
    const float mask = draw.at(p, t, s, b, h, i, j, lane);
    ScoreGrad grad;
    grad.live = true;
    grad.kept = mask != 0.0F;
    if constexpr(NeedDv)
    {
        if(grad.kept)
            grad.keptP = prob * (s.dropoutScale * mask);
    }
    if constexpr(NeedDs)
    {
        const float maskedDp = grad.kept ? mask * dot(dout, v, p.dv, lane) : 0.0F;
        grad.ds = t.data[MASK] != nullptr
                      ? (s.dropoutScale * prob) * (maskedDp - d)
                      : prob * (s.dropoutScale * maskedDp - d);
    }
    return grad;
}

template <bool PartialBias>
__global__ __launch_bounds__(THREADS) void queryKernel(Problem p,
                                                       Buffers t,
                                                       uint64_t rows,
                                                       bool storeBias)
{
    const int lane = threadIdx.x % LANES;
    const int wave = threadIdx.x / LANES;
    const auto s = scalars(p, t);
    for(uint64_t row = uint64_t{blockIdx.x} * WAVES + wave; row < rows;
        row += uint64_t{gridDim.x} * WAVES)
    {
        const int i = row % p.sq, h = (row / p.sq) % p.heads, b = row / p.sq / p.heads;
        const Batch g = batchGeometry(p, t, b);
        const bool live = i < g.nq;
        if(!PartialBias && !live && !storeBias && t.offsets[DQ] != nullptr)
            continue;
        Accumulator dq{t.data[DQ], p.views[DQ].stride[3], 0, {}};
        if(live || t.offsets[DQ] == nullptr)
        {
            dq.data += rowOffset(p, g, DQ, h, i);
            dq.width = p.dqk;
            dq.begin(lane);
        }
        float biasSum = 0.0F;
        Range keys = live ? visibleKeys(p, i, g.nq, g.nk) : Range{0, 0};
        if(keys.begin < keys.end)
        {
            const float lse = savedLse(p, t, g, h, i);
            // Some external forward implementations save +inf for an empty
            // row. Both conventions are handled by the reference as dead.
            if(isinf(lse))
                keys = {0, 0};
            else
            {
                const auto q = inputRow(p, t, g, Q, h, i);
                const auto dout = inputRow(p, t, g, DO, h, i);
                const float d = computeDelta(p, t, g, s, h, i, dout, lane);
                // Subsequent same-stream passes only read Delta for visible,
                // nonempty rows, so dead rows need no workspace writes.
                if(t.rowDelta != nullptr && lane == 0)
                    t.rowDelta[row] = d;
                const float slope = alibiSlope(p, h);
                const int kh = h / (p.heads / p.keyHeads);
                const int vh = h / (p.heads / p.valueHeads);
                MaskDraw draw;
                for(int j = keys.begin; j < keys.end; ++j)
                {
                    const auto k = inputRow(p, t, g, K, kh, j);
                    const auto v = inputRow(p, t, g, V, vh, j);
                    const auto grad = scoreGrad<true, false>(
                        p, t, s, q, k, dout, v, lse, d, slope, b, h, i, j, draw, lane);
                    if(grad.live)
                        dq.add(grad.ds * s.scale, k, lane);
                    if constexpr(PartialBias)
                    {
                        if(lane == 0)
                            biasSum += grad.ds;
                    }
                    else if(storeBias && lane == 0)
                        t.data[DBIAS][scoreOffset(p.views[DBIAS], b, h, i, j)] = grad.ds;
                }
            }
        }
        dq.store(lane);
        if constexpr(PartialBias)
        {
            // Every declared row has one writer, including dead/packed rows
            // and empty windows. No workspace initialization is required.
            if(lane == 0)
                t.biasPartials[row] = biasSum;
        }
        else if(storeBias)
        {
            const auto& view = p.views[DBIAS];
            const Range written = keys.begin < keys.end ? keys : Range{0, 0};
            for(int64_t j = lane; j < written.begin; j += LANES)
                t.data[DBIAS][scoreOffset(view, b, h, i, static_cast<int>(j))] = 0.0F;
            for(int64_t j = static_cast<int64_t>(written.end) + lane; j < p.sk; j += LANES)
                t.data[DBIAS][scoreOffset(view, b, h, i, static_cast<int>(j))] = 0.0F;
        }
    }
}

template <bool WriteK, bool WriteV>
__device__ void keyRow(const Problem& p,
                       const Buffers& t,
                       const Scalars& s,
                       uint64_t row,
                       int lane)
{
    const int heads = WriteK ? p.keyHeads : p.valueHeads;
    const int j = row % p.sk, khv = (row / p.sk) % heads, b = row / p.sk / heads;
    const Batch g = batchGeometry(p, t, b);
    const bool live = j < g.nk;
    Accumulator dk{t.data[DK], p.views[DK].stride[3], 0, {}};
    Accumulator dv{t.data[DV], p.views[DV].stride[3], 0, {}};
    if constexpr(WriteK)
    {
        if(live || t.offsets[DK] == nullptr)
        {
            dk.data += rowOffset(p, g, DK, khv, j);
            dk.width = p.dqk;
            dk.begin(lane);
        }
    }
    if constexpr(WriteV)
    {
        if(live || t.offsets[DV] == nullptr)
        {
            dv.data += rowOffset(p, g, DV, khv, j);
            dv.width = p.dv;
            dv.begin(lane);
        }
    }
    if(live)
    {
        const Range queries = visibleQueries(p, j, g.nq, g.nk);
        const int group = p.heads / heads;
        for(int h = khv * group; queries.begin < queries.end && h < (khv + 1) * group; ++h)
        {
            const auto k = inputRow(p, t, g, K, h / (p.heads / p.keyHeads), j);
            InputRow v{};
            if constexpr(WriteK)
                v = inputRow(p, t, g, V, h / (p.heads / p.valueHeads), j);
            const float slope = alibiSlope(p, h);
            MaskDraw draw;
            for(int i = queries.begin; i < queries.end; ++i)
            {
                const float lse = savedLse(p, t, g, h, i);
                if(isinf(lse))
                    continue;
                const auto q = inputRow(p, t, g, Q, h, i);
                const auto dout = inputRow(p, t, g, DO, h, i);
                float d = 0.0F;
                if constexpr(WriteK)
                    d = rowDelta(p, t, g, s, b, h, i, dout, lane);
                const auto grad = scoreGrad<WriteK, WriteV>(
                    p, t, s, q, k, dout, v, lse, d, slope, b, h, i, j, draw, lane);
                if constexpr(WriteK)
                {
                    if(grad.live)
                        dk.add(grad.ds * s.scale, q, lane);
                }
                if constexpr(WriteV)
                {
                    if(grad.kept)
                        dv.add(grad.keptP, dout, lane);
                }
            }
        }
    }
    if constexpr(WriteK)
        dk.store(lane);
    if constexpr(WriteV)
        dv.store(lane);
}

__global__ __launch_bounds__(THREADS) void keyKernel(Problem p,
                                                     Buffers t,
                                                     uint64_t keyRows,
                                                     uint64_t rows)
{
    const int lane = threadIdx.x % LANES;
    const int wave = threadIdx.x / LANES;
    const auto s = scalars(p, t);
    for(uint64_t row = uint64_t{blockIdx.x} * WAVES + wave; row < rows;
        row += uint64_t{gridDim.x} * WAVES)
    {
        if(p.keyHeads == p.valueHeads)
            keyRow<true, true>(p, t, s, row, lane);
        else if(row < keyRows)
            keyRow<true, false>(p, t, s, row, lane);
        else
            keyRow<false, true>(p, t, s, row - keyRows, lane);
    }
}

// One workgroup owns each broadcast destination. Its waves visit fixed,
// disjoint subsets of the source query rows, then reduce in a fixed order.
__global__ __launch_bounds__(THREADS) void reduceBiasKernel(Problem p, Buffers t, uint64_t count)
{
    const int lane = threadIdx.x % LANES;
    const int wave = threadIdx.x / LANES;
    __shared__ float partial[WAVES];
    const auto s = scalars(p, t);
    const int nb = p.dbiasBatch == 1 ? p.batch : 1;
    const int nh = p.dbiasHeads == 1 ? p.heads : 1;
    const int ni = p.dbiasQueries == 1 ? p.sq : 1;
    for(uint64_t out = blockIdx.x; out < count; out += gridDim.x)
    {
        uint64_t rem = out;
        const int j0 = rem % p.dbiasKeys;
        rem /= p.dbiasKeys;
        const int i0 = rem % p.dbiasQueries;
        rem /= p.dbiasQueries;
        const int h0 = rem % p.dbiasHeads, b0 = rem / p.dbiasHeads;
        float sum = 0.0F;
        const uint64_t rows = static_cast<uint64_t>(nb) * nh * ni;
        for(uint64_t row = wave; row < rows; row += WAVES)
        {
            const int i = i0 + row % ni, h = h0 + (row / ni) % nh, b = b0 + row / ni / nh;
            const Batch g = batchGeometry(p, t, b);
            if(i >= g.nq)
                continue;
            auto keys = visibleKeys(p, i, g.nq, g.nk);
            if(p.dbiasKeys != 1)
                keys = {max(j0, keys.begin), min(j0 + 1, keys.end)};
            if(keys.begin >= keys.end)
                continue;
            const float lse = savedLse(p, t, g, h, i);
            if(isinf(lse))
                continue;
            const auto q = inputRow(p, t, g, Q, h, i);
            const auto dout = inputRow(p, t, g, DO, h, i);
            const float d = rowDelta(p, t, g, s, b, h, i, dout, lane);
            const float slope = alibiSlope(p, h);
            const int kh = h / (p.heads / p.keyHeads), vh = h / (p.heads / p.valueHeads);
            MaskDraw draw;
            for(int j = keys.begin; j < keys.end; ++j)
            {
                const auto k = inputRow(p, t, g, K, kh, j);
                const auto v = inputRow(p, t, g, V, vh, j);
                const auto grad = scoreGrad<true, false>(
                    p, t, s, q, k, dout, v, lse, d, slope, b, h, i, j, draw, lane);
                sum += grad.ds;
            }
        }
        if(lane == 0)
            partial[wave] = sum;
        __syncthreads();
        if(threadIdx.x == 0)
        {
            float result = 0.0F;
            for(int w = 0; w < WAVES; ++w)
                result += partial[w];
            t.data[DBIAS][scoreOffset(p.views[DBIAS], b0, h0, i0, j0)] = result;
        }
        __syncthreads();
    }
}

// Fixed row partitions per thread, then a fixed wave and workgroup sum.
// No atomics, and no score reconstruction in the scalar-bias path.
__global__ __launch_bounds__(THREADS) void reduceScalarBiasKernel(Buffers t, uint64_t rows)
{
    __shared__ float partial[WAVES];
    const int tid = threadIdx.x;
    float sum = 0.0F;
    for(uint64_t row = tid; row < rows; row += THREADS)
        sum += t.biasPartials[row];
    sum = laneSum(sum);
    if(tid % LANES == 0)
        partial[tid / LANES] = sum;
    __syncthreads();
    if(tid == 0)
    {
        float result = 0.0F;
        for(int w = 0; w < WAVES; ++w)
            result += partial[w];
        t.data[DBIAS][0] = result;
    }
}

unsigned blocks(uint64_t work, unsigned perBlock)
{
    constexpr unsigned MAX_BLOCKS = 65535;
    const uint64_t count = work / perBlock + (work % perBlock != 0);
    return count > MAX_BLOCKS ? MAX_BLOCKS : static_cast<unsigned>(count);
}
} // namespace

hipError_t resolveKernels()
{
    const void* kernels[] = {reinterpret_cast<const void*>(queryKernel<false>),
                             reinterpret_cast<const void*>(queryKernel<true>),
                             reinterpret_cast<const void*>(keyKernel),
                             reinterpret_cast<const void*>(reduceBiasKernel),
                             reinterpret_cast<const void*>(reduceScalarBiasKernel)};
    for(const void* kernel : kernels)
    {
        hipFuncAttributes attributes{};
        const auto status = hipFuncGetAttributes(&attributes, kernel);
        if(status != hipSuccess)
            return status;
    }
    return hipSuccess;
}

hipError_t launch(const Problem& p, const Buffers& t, hipStream_t stream)
{
    const bool storeBias = t.data[DBIAS] != nullptr && p.dbiasBatch == p.batch
                           && p.dbiasHeads == p.heads && p.dbiasQueries == p.sq
                           && p.dbiasKeys == p.sk;
    const uint64_t queries = static_cast<uint64_t>(p.batch) * p.heads * p.sq;
    const uint64_t keyRows = static_cast<uint64_t>(p.batch) * p.keyHeads * p.sk;
    const uint64_t rows = p.keyHeads == p.valueHeads
                              ? keyRows
                              : keyRows + static_cast<uint64_t>(p.batch) * p.valueHeads * p.sk;
    if(t.biasPartials != nullptr)
        queryKernel<true><<<blocks(queries, WAVES), THREADS, 0, stream>>>(p, t, queries, false);
    else
        queryKernel<false><<<blocks(queries, WAVES), THREADS, 0, stream>>>(
            p, t, queries, storeBias);
    auto status = hipGetLastError();
    if(status != hipSuccess)
        return status;
    keyKernel<<<blocks(rows, WAVES), THREADS, 0, stream>>>(p, t, keyRows, rows);
    status = hipGetLastError();
    if(status != hipSuccess)
        return status;
    if(t.biasPartials != nullptr)
    {
        reduceScalarBiasKernel<<<1, THREADS, 0, stream>>>(t, queries);
        status = hipGetLastError();
    }
    else if(t.data[DBIAS] != nullptr && !storeBias)
    {
        const uint64_t count = static_cast<uint64_t>(p.dbiasBatch) * p.dbiasHeads * p.dbiasQueries
                               * p.dbiasKeys;
        reduceBiasKernel<<<blocks(count, 1), THREADS, 0, stream>>>(p, t, count);
        status = hipGetLastError();
    }
    return status;
}
} // namespace hip_kernel_provider::gfx1250_sdpa_engine::fp32_backward
