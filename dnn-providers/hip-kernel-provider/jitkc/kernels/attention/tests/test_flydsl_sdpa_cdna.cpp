// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// jitkc-ctest: off (takes FlyDSL instance specs and a CDNA device; run by hand)
// flydsl_sdpa_cdna: the drop-in port of hipDNN's FlyDSL CDNA SDPA generic prefill kernel.
//
// For each spec (one FlyDSL instance's knob vector), compiles the jitkc kernel and checks:
//   1. ABI: the kernarg offsets and sizes equal the FlyDSL object's 70-argument, 932-byte layout
//      (pointer + 40-byte FlydslLayout4 per tensor), so one packed argument block launches either.
//   2. Against the shipped FlyDSL object (JITKC_FLY_DIR/<name>.hsaco, when present) on the same
//      argument block and buffers: O and LSE compared bit for bit, whole buffers.
//   3. Against a double-precision CPU reference of the contract: causal diagonal offset and
//      window, key padding, GQA/MQA with V's own group, runtime Q/K and V widths, bias (vectorized
//      in the query's dtype, or strided f32 / 16-bit at any key stride), sinks (f32 / 16-bit /
//      other 16-bit), Philox dropout, per-batch lengths with padded-row fill, packed (THD)
//      sequences, LSE through its own strides.
// JITKC_SDPA_BENCH=1 times both on prefill shapes, interleaved, medians (one GPU).
//
//   jitkc_test_flydsl_sdpa_cdna <kernels dir> <target> <spec>...
//   spec: <name>:dtype=bf16,head_dim=128,...   (knobs; name picks the .hsaco)
#include "common/test_util.h"
#include "jitkc/jitkc.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <limits>
#include <map>
#include <random>
#include <utility>

using namespace jitkc_test;

namespace
{

struct Spec
{
    std::string name;
    std::map<std::string, std::string> knobs;
    int geti(const std::string& k, int d) const
    {
        const auto it = knobs.find(k);
        return it == knobs.end() ? d : std::stoi(it->second);
    }
    std::string get(const std::string& k, const std::string& d) const
    {
        const auto it = knobs.find(k);
        return it == knobs.end() ? d : it->second;
    }
};

Spec parseSpec(const std::string& s)
{
    Spec sp;
    const size_t colon = s.find(':');
    sp.name = colon == std::string::npos ? "" : s.substr(0, colon);
    const std::string rest = colon == std::string::npos ? s : s.substr(colon + 1);
    size_t pos = 0;
    while(pos < rest.size())
    {
        const size_t comma = rest.find(',', pos);
        const std::string kv
            = rest.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        pos = comma == std::string::npos ? rest.size() : comma + 1;
        const size_t eq = kv.find('=');
        sp.knobs[kv.substr(0, eq)] = kv.substr(eq + 1);
    }
    return sp;
}

// ---------------------------------------------------------------- Philox4x32-10 (AOTriton)
std::array<uint32_t, 4> philox(uint64_t seed, uint64_t off)
{
    auto c0 = uint32_t(off);
    auto c1 = uint32_t(off >> 32);
    uint32_t c2 = 0;
    uint32_t c3 = 0;
    auto k0 = uint32_t(seed);
    auto k1 = uint32_t(seed >> 32);
    for(int r = 0; r < 10; ++r)
    {
        const uint32_t p0 = c0;
        const uint32_t p2 = c2;
        c0 = uint32_t((uint64_t(0xCD9E8D57u) * p2) >> 32) ^ c1 ^ k0;
        c2 = uint32_t((uint64_t(0xD2511F53u) * p0) >> 32) ^ c3 ^ k1;
        c1 = 0xCD9E8D57u * p2;
        c3 = 0xD2511F53u * p0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return {c0, c1, c2, c3};
}

// ---------------------------------------------------------------- one problem
enum Mode
{
    DENSE,
    PADDED, // varlen_flags bit 0: per-batch lengths, padded rows get O = 0, LSE = -inf
    PACKED, // bit 2: THD through the row-offset tables
    PACKED_LENS, // bits 0 + 2: lengths from the arrays, origins from the tables
    PACKED_LENS_QTABLE // bits 0 + 2 + 3: query counts from the table
};

struct Prob
{
    int b = 1, sq = 128, skv = 128, hq = 2, hk = 2, hv = 2;
    int d = 64, dv = 64; // runtime Q/K and V widths
    bool bhsd = false, br = false;
    int left = -1,
        right = 0; // causal: window left extent (-1 none), diagonal offset past the alignment
    float scale = 0;
    Mode mode = DENSE;
    std::vector<int> lq, lkv, offq, offkv;
    int bias
        = 0; // 0 none, 1 full [b, h, sq, skv], 2 broadcast [1, 1, sq, skv], 3 key-broadcast [b, h, sq, 1] (strided)
    bool biasF32 = false; // strided objects: an f32 bias
    int sink = 0; // 0 none, 1 f32, 2 query dtype, 3 the other 16-bit dtype
    float dropout = 0;
    bool lse = true;
    std::string tag;
};

struct Run
{
    Buf *q = nullptr, *k = nullptr, *v = nullptr, *o = nullptr, *l = nullptr, *b = nullptr,
        *s = nullptr;
    void *seqq = nullptr, *seqkv = nullptr, *offq = nullptr, *offkv = nullptr, *seed = nullptr,
         *off1 = nullptr;
    std::array<int64_t, 3> qs{}; // (batch, seq, head) element strides
    std::array<int64_t, 3> ks{};
    std::array<int64_t, 3> vs{};
    std::array<int64_t, 3> os{};
    std::array<int64_t, 3> ls{};
    std::array<int64_t, 4> bs = {0, 0, 0, 0}; // bias: batch, head, query, key
    int32_t flags = 0, threshold = 0, sinkOn = 0, diag = 0, winLo = -(1 << 30);
    float dscale = 1;
    uint64_t seedV = 0, off1V = 0;
    int64_t off2 = 0;
    int totq = 0, totkv = 0;
    ~Run()
    {
        for(Buf* buf : {q, k, v, o, l, b, s})
        {
            delete buf;
        }
        for(void* p : {seqq, seqkv, offq, offkv, seed, off1})
        {
            if(p != nullptr)
            {
                (void)hipFree(p);
            }
        }
    }
};

void* devInts(const std::vector<int32_t>& v)
{
    void* p;
    HIP_OK(hipMalloc(&p, std::max<size_t>(4, v.size() * 4)));
    HIP_OK(hipMemcpy(p, v.data(), v.size() * 4, hipMemcpyHostToDevice));
    return p;
}

void strides3(bool bhsd, int s, int h, int d, std::array<int64_t, 3>& st)
{
    if(bhsd)
    {
        st[0] = int64_t(h) * s * d, st[1] = d, st[2] = int64_t(s) * d;
    }
    else
    {
        st[0] = int64_t(s) * h * d, st[1] = int64_t(h) * d, st[2] = d;
    }
}

bool packedMode(Mode m)
{
    return m == PACKED || m == PACKED_LENS || m == PACKED_LENS_QTABLE;
}

void setup(const Prob& p, const std::string& dt, std::mt19937& rng, Run& r)
{
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    const bool packed = packedMode(p.mode);
    if(packed)
    {
        r.totq = *std::ranges::max_element(p.offq) + p.sq;
        r.totkv = *std::ranges::max_element(p.offkv) + p.skv;
        r.qs[1] = int64_t(p.hq) * p.d, r.qs[2] = p.d, r.qs[0] = 0;
        r.ks[1] = int64_t(p.hk) * p.d, r.ks[2] = p.d, r.ks[0] = 0;
        r.vs[1] = int64_t(p.hv) * p.dv, r.vs[2] = p.dv, r.vs[0] = 0;
        r.os[1] = int64_t(p.hq) * p.dv, r.os[2] = p.dv, r.os[0] = 0;
        r.ls[0] = 0, r.ls[1] = 1, r.ls[2] = r.totq; // LSE [h, total]
        r.q = new Buf(dt, size_t(r.totq) * p.hq * p.d);
        r.k = new Buf(dt, size_t(r.totkv) * p.hk * p.d);
        r.v = new Buf(dt, size_t(r.totkv) * p.hv * p.dv);
        r.o = new Buf(dt, size_t(r.totq) * p.hq * p.dv);
        r.l = new Buf("f32", size_t(r.totq) * p.hq);
    }
    else
    {
        strides3(p.bhsd, p.sq, p.hq, p.d, r.qs);
        strides3(p.bhsd, p.skv, p.hk, p.d, r.ks);
        strides3(p.bhsd, p.skv, p.hv, p.dv, r.vs);
        strides3(p.bhsd, p.sq, p.hq, p.dv, r.os);
        r.ls[0] = int64_t(p.hq) * p.sq, r.ls[1] = 1, r.ls[2] = p.sq; // [b, h, sq]
        r.q = new Buf(dt, size_t(p.b) * p.sq * p.hq * p.d);
        r.k = new Buf(dt, size_t(p.b) * p.skv * p.hk * p.d);
        r.v = new Buf(dt, size_t(p.b) * p.skv * p.hv * p.dv);
        r.o = new Buf(dt, size_t(p.b) * p.sq * p.hq * p.dv);
        r.l = new Buf("f32", size_t(p.b) * p.hq * p.sq);
    }
    for(Buf* b : {r.q, r.k, r.v})
    {
        for(size_t i = 0; i < b->n; ++i)
        {
            b->set(i, u(rng));
        }
        b->up();
    }
    HIP_OK(hipMemset(r.o->dev, 0x7b, r.o->host.size()));
    HIP_OK(hipMemset(r.l->dev, 0x7b, r.l->host.size()));
    if(p.bias != 0)
    {
        const std::string bt = p.biasF32 ? "f32" : dt;
        if(p.bias == 1)
        {
            r.b = new Buf(bt, size_t(p.b) * p.hq * p.sq * p.skv);
            r.bs[0] = int64_t(p.hq) * p.sq * p.skv, r.bs[1] = int64_t(p.sq) * p.skv,
            r.bs[2] = p.skv, r.bs[3] = 1;
        }
        else if(p.bias == 2)
        {
            r.b = new Buf(bt, size_t(p.sq) * p.skv);
            r.bs[0] = 0, r.bs[1] = 0, r.bs[2] = p.skv, r.bs[3] = 1;
        }
        else
        {
            r.b = new Buf(bt, size_t(p.b) * p.hq * p.sq);
            r.bs[0] = int64_t(p.hq) * p.sq, r.bs[1] = p.sq, r.bs[2] = 1, r.bs[3] = 0;
        }
        for(size_t i = 0; i < r.b->n; ++i)
        {
            r.b->set(i, 2.0f * u(rng));
        }
        r.b->up();
    }
    if(p.sink != 0)
    {
        std::string st;
        if(p.sink == 1)
        {
            st = "f32";
        }
        else if(p.sink == 2)
        {
            st = dt;
        }
        else
        {
            st = dt == "bf16" ? "f16" : "bf16";
        }
        r.s = new Buf(st, size_t(p.hq));
        for(int h = 0; h < p.hq; ++h)
        {
            r.s->set(h, h == 0 ? 3.0f : 1.5f * u(rng));
        }
        r.s->up();
        if(p.sink == 1)
        {
            r.sinkOn = 2;
        }
        else
        {
            r.sinkOn = p.sink == 2 ? 1 : 3;
        }
    }
    if(p.dropout > 0)
    {
        r.seedV = 0x1234567890abcdefull;
        r.off1V = 77;
        r.off2 = 5 + (int64_t(3) << 32);
        const double t = (double(p.dropout) - 0.5) * 4294967296.0;
        r.threshold = int32_t(std::max(-2147483648.0, std::min(2147483647.0, std::floor(t))));
        r.dscale = float(1.0 / (1.0 - p.dropout));
        HIP_OK(hipMalloc(&r.seed, 8));
        HIP_OK(hipMalloc(&r.off1, 8));
        HIP_OK(hipMemcpy(r.seed, &r.seedV, 8, hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(r.off1, &r.off1V, 8, hipMemcpyHostToDevice));
    }
    if(p.dropout <= 0 && (std::getenv("JITKC_SDPA_KEEPALL") != nullptr))
    {
        r.threshold = INT32_MIN; // a dropout object run as keep-all (diagnostics)
    }
    const int br = p.br ? 2 : 0;
    if(p.mode == PADDED)
    {
        r.flags = 1 | br;
    }
    if(p.mode == PACKED)
    {
        r.flags = 4 | br;
    }
    if(p.mode == PACKED_LENS)
    {
        r.flags = 1 | 4 | br;
    }
    if(p.mode == PACKED_LENS_QTABLE)
    {
        r.flags = 1 | 4 | 8 | br;
    }
    const int align = p.br ? p.skv - p.sq : 0;
    r.diag = align + p.right;
    r.winLo = p.left >= 0 ? align - p.left : -(1 << 30);
    if(!p.lq.empty())
    {
        r.seqq = devInts(p.lq);
        r.seqkv = devInts(p.lkv);
    }
    if(packed)
    {
        r.offq = devInts(p.offq);
        r.offkv = devInts(p.offkv);
    }
}

// The kernel arguments, by the descriptor's (FlyDSL's) names; unused tensors are O, as the pack passes them.
void bindArgs(jitkcArgs_t* a, const Prob& p, bool vMask, Run& r)
{
    void* o = r.o->dev;
    const auto setPtr = [&](const char* n, const void* v) { jitkcArgsSetPtr(a, n, v ? v : o); };
    const auto setInt = [&](const char* n, int64_t v) { jitkcArgsSetInt(a, n, v); };
    for(const char* t : {"q",
                         "k",
                         "v",
                         "o",
                         "lse",
                         "seqlenq",
                         "seqlenkv",
                         "blocktable",
                         "bias",
                         "wso",
                         "wslse",
                         "sink",
                         "rowoffq",
                         "rowoffkv",
                         "dropoutseed",
                         "dropoutoffset"})
    {
        // FlydslLayout4 (bshdLayout of Q, as the pack passes it); the kernels never read it.
        const std::array<int64_t, 4> e = {p.b, p.sq, p.hq, p.d};
        for(int i = 0; i < 4; ++i)
        {
            setInt((std::string(t) + "_e" + std::to_string(i)).c_str(), e[i]);
        }
        const std::array<int64_t, 3> s = {int64_t(p.sq) * p.hq * p.d, int64_t(p.hq) * p.d, p.d};
        for(int i = 0; i < 3; ++i)
        {
            setInt((std::string(t) + "_s" + std::to_string(i)).c_str(), s[i]);
        }
    }
    setPtr("Q", r.q->dev), setPtr("K", r.k->dev), setPtr("V", r.v->dev), setPtr("O", o),
        setPtr("LSE", p.lse ? r.l->dev : o);
    setInt("seq_len", p.sq), setInt("seq_len_kv", p.skv);
    setPtr("SeqLenQ", r.seqq), setPtr("SeqLenKv", r.seqkv), setPtr("BlockTable", nullptr),
        setInt("varlen_flags", r.flags);
    jitkcArgsSetFloat(a, "sm_scale", (p.scale != 0.0f) ? p.scale : 1.0 / std::sqrt(double(p.d)));
    setInt("num_heads_q", p.hq), setInt("num_heads_kv", p.hk);
    setInt("stride_q_n", r.qs[1]), setInt("stride_kv_n", r.ks[1]), setInt("lse_on", p.lse ? 1 : 0),
        setInt("diag_offset", r.diag);
    setInt("stride_q_b", r.qs[0]), setInt("stride_q_h", r.qs[2]);
    setInt("stride_o_b", r.os[0]), setInt("stride_o_n", r.os[1]), setInt("stride_o_h", r.os[2]);
    setInt("stride_kv_b", r.ks[0]), setInt("stride_kv_h", r.ks[2]), setInt("window_lo", r.winLo);
    setPtr("Bias", (r.b != nullptr) ? r.b->dev : nullptr), setInt("bias_stride0", r.bs[2]),
        setInt("stride_bias_b", r.bs[0]), setInt("stride_bias_h", r.bs[1]);
    setInt("stride_v_n", r.vs[1]), setInt("stride_v_b", r.vs[0]), setInt("stride_v_h", r.vs[2]);
    setInt("head_dim_qk", vMask ? (p.d | (p.dv << 16)) : p.d);
    setPtr("WsO", nullptr), setPtr("WsLse", nullptr), setInt("num_splits", 1);
    setPtr("Sink", (r.s != nullptr) ? r.s->dev : nullptr), setInt("sink_stride", 1),
        setInt("sink_on", r.sinkOn);
    setInt("stride_lse_b", r.ls[0]), setInt("stride_lse_h", r.ls[2]),
        setInt("stride_lse_n", r.ls[1]);
    setInt("stride_bias_k", r.bs[3]), setInt("bias_f32", p.biasF32 ? 1 : 0);
    setPtr("RowOffQ", r.offq), setPtr("RowOffKv", r.offkv), setPtr("DropoutSeed", r.seed),
        setPtr("DropoutOffset", r.off1);
    setInt("dropout_offset2_lo", int32_t(uint32_t(r.off2))),
        setInt("dropout_offset2_hi", int32_t(uint32_t(uint64_t(r.off2) >> 32)));
    setInt("idropout_p", r.threshold);
    jitkcArgsSetFloat(a, "dropout_scale", r.dscale);
    setInt("v_group", p.hq / p.hv);
    setInt("batch_size", p.b);
}

// ---------------------------------------------------------------- CPU reference (contract)
struct Ref
{
    std::vector<double> o, l;
    std::vector<char> wO, wL;
};

void reference(const Prob& p, bool causal, const Run& r, Ref& ref)
{
    const bool packed = packedMode(p.mode);
    const double scale = (p.scale != 0.0f) ? p.scale : 1.0 / std::sqrt(double(p.d));
    ref.o.assign(r.o->n, 0.0);
    ref.wO.assign(r.o->n, 0);
    ref.l.assign(r.l->n, 0.0);
    ref.wL.assign(r.l->n, 0);
    const int kg = p.hq / p.hk;
    const int vg = p.hq / p.hv;
    std::vector<double> s(std::max(p.skv, 1));
    std::vector<char> keep(std::max(p.skv, 1));
    const auto clampL = [](int v, int hi) { return std::max(0, std::min(v, hi)); };
    for(int b = 0; b < p.b; ++b)
    {
        int lenq = p.sq;
        int lenkv = p.skv;
        int slotq = p.sq;
        int64_t tokq = 0;
        int64_t tokkv = 0;
        if(p.mode == PADDED)
        {
            lenq = clampL(p.lq[b], p.sq), lenkv = clampL(p.lkv[b], p.skv);
        }
        if(packed)
        {
            const int vq = clampL(p.offq[b + 1] - p.offq[b], p.sq);
            const int vkv = clampL(p.offkv[b + 1] - p.offkv[b], p.skv);
            tokq = p.offq[b], tokkv = p.offkv[b];
            lenq = slotq = vq, lenkv = vkv;
            if(p.mode != PACKED)
            {
                lenq = clampL(p.lq[b], p.sq), lenkv = clampL(p.lkv[b], p.skv);
                if(p.mode == PACKED_LENS_QTABLE)
                {
                    lenq = vq;
                }
                slotq = lenq;
            }
        }
        const int align = p.br ? lenkv - lenq : 0;
        for(int h = 0; h < p.hq; ++h)
        {
            const int kh = h / kg;
            const int vh = h / vg;
            for(int i = 0; i < slotq; ++i)
            {
                const int64_t lidx = b * r.ls[0] + (tokq + i) * r.ls[1] + h * r.ls[2];
                const int64_t obase = b * r.os[0] + (tokq + i) * r.os[1] + h * r.os[2];
                if(i >= lenq)
                {
                    for(int c = 0; c < p.dv; ++c)
                    {
                        ref.o[obase + c] = 0, ref.wO[obase + c] = 1;
                    }
                    if(p.lse)
                    {
                        ref.l[lidx] = -std::numeric_limits<double>::infinity(), ref.wL[lidx] = 1;
                    }
                    continue;
                }
                double mx = -std::numeric_limits<double>::infinity();
                for(int j = 0; j < lenkv; ++j)
                {
                    const bool masked
                        = causal
                          && ((j > i + align + p.right) || (p.left >= 0 && j < i + align - p.left));
                    double acc = 0;
                    for(int c = 0; c < p.d; ++c)
                    {
                        acc += double(
                                   r.q->get(b * r.qs[0] + (tokq + i) * r.qs[1] + h * r.qs[2] + c))
                               * r.k->get(b * r.ks[0] + (tokkv + j) * r.ks[1] + kh * r.ks[2] + c);
                    }
                    double v = acc * scale;
                    if(p.bias != 0)
                    {
                        v += r.b->get(b * r.bs[0] + h * r.bs[1] + int64_t(i) * r.bs[2]
                                      + j * r.bs[3]);
                    }
                    s[j] = masked ? -std::numeric_limits<double>::infinity() : v;
                    mx = std::max(mx, s[j]);
                    keep[j] = 1;
                    if(p.dropout > 0)
                    {
                        const uint64_t stride = (uint64_t(p.skv) + 3) / 4;
                        const uint64_t off = r.off1V + uint64_t(r.off2)
                                             + ((uint64_t(b) * p.hq + h) * p.sq + i) * stride
                                             + j / 4;
                        const std::array<uint32_t, 4> w = philox(r.seedV, off);
                        // Signed comparison: the threshold is an int32 and may be negative.
                        const auto word = static_cast<int32_t>(w[j % 4]);
                        keep[j] = static_cast<char>(word > r.threshold);
                    }
                }
                const double sinkv = (p.sink != 0) ? double(r.s->get(h))
                                                   : -std::numeric_limits<double>::infinity();
                const double m = std::max(mx, sinkv);
                if(m == -std::numeric_limits<double>::infinity()
                   || mx == -std::numeric_limits<double>::infinity())
                {
                    for(int c = 0; c < p.dv; ++c)
                    {
                        ref.o[obase + c] = 0, ref.wO[obase + c] = 1;
                    }
                    if(p.lse)
                    {
                        ref.l[lidx]
                            = (p.sink != 0) ? sinkv : -std::numeric_limits<double>::infinity(),
                            ref.wL[lidx] = 1;
                    }
                    continue;
                }
                double l = 0;
                for(int j = 0; j < lenkv; ++j)
                {
                    l += s[j] = std::exp(s[j] - m);
                }
                if(p.sink != 0)
                {
                    l += std::exp(sinkv - m);
                }
                if(p.lse)
                {
                    ref.l[lidx] = m + std::log(l), ref.wL[lidx] = 1;
                }
                for(int c = 0; c < p.dv; ++c)
                {
                    double acc = 0;
                    for(int j = 0; j < lenkv; ++j)
                    {
                        if(s[j] != 0 && (keep[j] != 0))
                        {
                            acc += s[j]
                                   * r.v->get(b * r.vs[0] + (tokkv + j) * r.vs[1] + vh * r.vs[2]
                                              + c);
                        }
                    }
                    ref.o[obase + c] = acc / l * (p.dropout > 0 ? 1.0 / (1.0 - p.dropout) : 1.0);
                    ref.wO[obase + c] = 1;
                }
            }
        }
    }
}

struct Launch
{
    hipModule_t mod = nullptr;
    hipFunction_t fn = nullptr;
    std::array<uint32_t, 3> grid{1, 1, 1};
    std::array<uint32_t, 3> block{1, 1, 1};
    void run(std::vector<uint8_t>& kargs) const
    {
        size_t ks = kargs.size();
        std::array<void*, 5> cfg = {HIP_LAUNCH_PARAM_BUFFER_POINTER,
                                    kargs.data(),
                                    HIP_LAUNCH_PARAM_BUFFER_SIZE,
                                    &ks,
                                    HIP_LAUNCH_PARAM_END};
        HIP_OK(hipModuleLaunchKernel(fn,
                                     grid[0],
                                     grid[1],
                                     grid[2],
                                     block[0],
                                     block[1],
                                     block[2],
                                     0,
                                     nullptr,
                                     nullptr,
                                     cfg.data()));
    }
};

bool loadFile(const std::string& path, std::vector<char>& blob)
{
    FILE* f = std::fopen(path.c_str(), "rb");
    if(f == nullptr)
    {
        return false;
    }
    std::array<char, 65536> buf;
    size_t n;
    while((n = std::fread(buf.data(), 1, buf.size(), f)) > 0)
    {
        blob.insert(blob.end(), buf.data(), buf.data() + n);
    }
    std::fclose(f);
    return true;
}

// FlyDSL's layout (generators/_sdpa_cdna_build.py _signature(_PARAMS["generic"])): 70 arguments, 932 bytes.
const auto FLY_OFFSETS = std::to_array<uint32_t>(
    {0,   8,   48,  56,  96,  104, 144, 152, 192, 200, 240, 244, 248, 256, 296, 304, 344, 352,
     392, 396, 400, 404, 408, 412, 416, 420, 424, 428, 432, 436, 440, 444, 448, 452, 456, 464,
     504, 508, 512, 516, 520, 524, 528, 536, 544, 584, 592, 632, 640, 648, 688, 692, 696, 700,
     704, 708, 712, 720, 728, 768, 776, 816, 824, 864, 872, 912, 916, 920, 924, 928});

std::vector<Prob> problemsFor(const Spec& sp)
{
    const int hd = sp.geti("head_dim", 128);
    const int hdv = sp.geti("head_dim_v", hd);
    const bool qkm = sp.geti("qk_mask", 0) == 1;
    const bool vMask = sp.geti("v_mask", 0) == 1;
    const bool causal = sp.geti("causal", 0) == 1;
    const bool bias = sp.geti("has_bias", 0) == 1;
    const bool kstr = sp.geti("bias_kstrided", 0) == 1;
    const bool sink = sp.geti("has_sink", 0) == 1;
    const bool drop = sp.geti("has_dropout", 0) == 1;
    const bool f32 = sp.get("dtype", "bf16") == "f32";
    const int kvAlign = sp.geti("kv_align", 0);
    // V with heads (and strides) of its own only on the objects that read V through them.
    const bool vOwn = qkm || hdv != hd;
    std::vector<std::pair<int, int>> widths;
    if(!qkm)
    {
        widths = {{hd, hdv}};
    }
    else if(vMask)
    {
        widths = {{hd, hd - 24}, {hd - 16, hd}};
    }
    else if(hdv == hd)
    {
        widths = {{hd, hd}, {hd - 24, hd - 24}};
    }
    else
    {
        widths = {{hd, hdv}, {hd - 24, hdv}};
    }
    std::vector<Prob> out;
    int k = 0;
    // A vectorized bias reads keys in runs of 4: the launch's key length a multiple of 4.
    const auto fixKv = [&](int skv) { return bias && !kstr ? (skv + 3) / 4 * 4 : skv; };
    for(auto [d, dv] : widths)
    {
        const auto add = [&](Prob p, const std::string& tag) {
            p.d = d, p.dv = dv, p.tag = tag;
            if(!vOwn)
            {
                p.hv = p.hk;
            }
            if(bias)
            {
                p.bias = kstr ? 1 + (k % 3) : 1 + (k % 2);
                p.biasF32 = kstr && (f32 || k % 2 == 1);
            }
            if(sink)
            {
                p.sink = 1 + (k % 3);
            }
            if(drop && !std::getenv("JITKC_SDPA_NODROP"))
            {
                p.dropout = k % 2 ? 0.3f : 0.15f;
            }
            ++k;
            out.push_back(p);
        };
        Prob p;
        if(kvAlign != 0)
        {
            p.sq = p.skv = 128;
            add(p, "dense128");
            p = Prob{};
            p.b = 2, p.sq = 200, p.skv = 192, p.hq = 4, p.hk = 2, p.hv = 1;
            add(p, "gqa-kv2-v1");
            p = Prob{};
            p.sq = 64, p.skv = 320, p.hq = p.hk = p.hv = 4, p.bhsd = true;
            add(p, "sq64-skv320");
            p = Prob{};
            p.sq = 1, p.skv = 512, p.scale = 0.07f;
            add(p, "decode-row");
            continue;
        }
        add(p, "dense128");
        p = Prob{};
        p.b = 2, p.sq = p.skv = 200, p.hq = 4, p.hk = 2, p.hv = 1;
        add(p, "gqa-kv2-v1");
        p = Prob{};
        p.sq = 77, p.skv = fixKv(77), p.hq = 3, p.hk = p.hv = 1, p.bhsd = true, p.br = true;
        add(p, "mqa-bhsd-br");
        p = Prob{};
        p.sq = 64, p.skv = 300, p.hq = p.hk = p.hv = 4;
        add(p, "sq64-skv300");
        p = Prob{};
        p.sq = 1, p.skv = fixKv(513), p.scale = 0.07f, p.br = true;
        add(p, "decode-row");
        if(causal)
        {
            p = Prob{};
            p.sq = p.skv = 300, p.hk = p.hv = 1, p.left = 37, p.br = true;
            add(p, "window37");
            p = Prob{};
            p.sq = 300, p.skv = 64, p.br = true;
            add(p, "keyless-br");
            p = Prob{};
            p.sq = p.skv = 200, p.right = 5;
            add(p, "band5");
            p = Prob{};
            p.sq = 130, p.skv = 70;
            add(p, "topleft-sq>skv");
        }
        p = Prob{};
        p.b = 3, p.sq = 150, p.skv = fixKv(170), p.mode = PADDED, p.lq = {150, 37, 0},
        p.lkv = {170, 101, 5}, p.br = true;
        add(p, "padded");
        p = Prob{};
        p.b = 3, p.sq = 100, p.skv = 120, p.mode = PACKED, p.offq = {0, 40, 140, 140},
        p.offkv = {0, 120, 160, 170};
        add(p, "packed");
        p = Prob{};
        p.b = 3, p.sq = 100, p.skv = 120, p.mode = PACKED_LENS, p.offq = {150, 0, 40, 300},
        p.offkv = {0, 130, 260, 300};
        p.lq = {90, 33, 100}, p.lkv = {120, 7, 40}, p.br = true;
        add(p, "packed-lens");
        p = Prob{};
        p.b = 2, p.sq = 70, p.skv = 92, p.mode = PACKED_LENS_QTABLE, p.offq = {0, 50, 120},
        p.offkv = {0, 90, 180};
        p.lq = {1, 1}, p.lkv = {60, 90};
        add(p, "packed-qtable");
        (void)f32;
    }
    return out;
}

double tolFor(const std::string& dt)
{
    if(dt == "f16")
    {
        return 4e-3;
    }
    return dt == "bf16" ? 2.5e-2 : 2e-5;
}

} // namespace

int main(int argc, char** argv)
{
    if(argc < 4)
    {
        std::fprintf(stderr, "usage: %s <kernels dir> <target> <name:knob=v,...>...\n", argv[0]);
        return 2;
    }
    const std::string root = argv[1];
    const std::string target = argv[2];
    const char* flyDir = std::getenv("JITKC_FLY_DIR");
    const bool bench = (std::getenv("JITKC_SDPA_BENCH") != nullptr)
                       && std::string(std::getenv("JITKC_SDPA_BENCH")) == "1";
    const bool noCheck = std::getenv("JITKC_SDPA_NOCHECK") != nullptr;
    const bool verbose = std::getenv("JITKC_SDPA_VERBOSE") != nullptr;
    jitkcContext_t* ctx;
    jitkcContextCreate(nullptr, &ctx);
    jitkc_test::requireJit(ctx, "test_flydsl_sdpa_cdna");
    jitkcDiag_t* d = nullptr;
    jitkcKernel_t* kern = nullptr;
    if(jitkcKernelLoadFile(
           ctx, (root + "/fwd_prefill_flydsl/flydsl_sdpa_cdna.jitkcd.json").c_str(), &kern, &d)
       != JITKC_STATUS_SUCCESS)
    {
        std::fprintf(stderr, "load: %s\n", jitkcDiagMessage(d));
        return 1;
    }
    std::mt19937 rng(11);
    int failures = 0;
    for(int ai = 3; ai < argc; ++ai)
    {
        Spec sp = parseSpec(argv[ai]);
        const std::string dt = sp.get("dtype", "bf16");
        jitkcKnobs_t* kn;
        jitkcKnobsCreate(kern, &kn);
        for(auto& [k, v] : sp.knobs)
        {
            const bool num
                = !v.empty()
                  && ((std::isdigit(static_cast<unsigned char>(v[0])) != 0) || v[0] == '-');
            const jitkcStatus_t s = num ? jitkcKnobsSetInt(kn, k.c_str(), std::stoi(v), &d)
                                        : jitkcKnobsSetEnum(kn, k.c_str(), v.c_str(), &d);
            if(s != JITKC_STATUS_SUCCESS)
            {
                std::fprintf(stderr, "knob %s: %s\n", k.c_str(), jitkcDiagMessage(d));
                return 1;
            }
        }
        const jitkcCompileOptions_t opts{
            .structSize = sizeof(jitkcCompileOptions_t), .emit = 0, .fusionJson = nullptr};
        jitkcArtifact_t* art = nullptr;
        const auto t0 = std::chrono::steady_clock::now();
        if(jitkcCompile(ctx, kern, kn, target.c_str(), &opts, &art, &d) != JITKC_STATUS_SUCCESS)
        {
            std::fprintf(stderr, "compile %s: %s\n", argv[ai], jitkcDiagMessage(d));
            failures++;
            continue;
        }
        const double cms
            = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                  .count();
        std::array<uint32_t, 80> offs{};
        size_t nargs = 0;
        jitkcArtifactArgOffsets(art, offs.data(), offs.size(), &nargs);
        const bool abi = nargs == FLY_OFFSETS.size()
                         && std::equal(FLY_OFFSETS.begin(), FLY_OFFSETS.end(), offs.begin());
        std::printf("%-72s compile %5.0f ms  abi %s\n",
                    sp.name.c_str(),
                    cms,
                    abi ? "= flydsl" : "MISMATCH");
        failures += static_cast<int>(!abi);

        Launch fly;
        bool haveFly = false;
        if((flyDir != nullptr) && !sp.name.empty())
        {
            std::vector<char> blob;
            if(loadFile(std::string(flyDir) + "/" + sp.name + ".hsaco", blob))
            {
                HIP_OK(hipModuleLoadData(&fly.mod, blob.data()));
                HIP_OK(hipModuleGetFunction(&fly.fn, fly.mod, "flash_attn_generic_kernel_0"));
                haveFly = true;
            }
        }
        Launch mine;
        {
            const void* co;
            size_t sz;
            jitkcArtifactCodeObject(art, &co, &sz);
            HIP_OK(hipModuleLoadData(&mine.mod, co));
            HIP_OK(hipModuleGetFunction(&mine.fn, mine.mod, jitkcArtifactSymbol(art)));
        }
        // Self-checks (run-to-run determinism): JITKC_SDPA_SELF=fly launches the FlyDSL object on both
        // sides, =jitkc the jitkc one.
        if(const char* self = std::getenv("JITKC_SDPA_SELF"); (self != nullptr) && haveFly)
        {
            if(std::string(self) == "fly")
            {
                mine.fn = fly.fn;
            }
            else
            {
                fly.fn = mine.fn;
            }
        }
        const bool causal = sp.geti("causal", 0) == 1;
        const bool vMask = sp.geti("v_mask", 0) == 1;
        double worst = 0;
        double worstL = 0;
        size_t bitDiffs = 0;
        size_t compared = 0;
        size_t nprob = 0;
        std::string worstTag;
        std::string diffTags;
        for(const Prob& p : noCheck ? std::vector<Prob>{} : problemsFor(sp))
        {
            Run r;
            setup(p, dt, rng, r);
            jitkcArgs_t* a;
            jitkcArgsCreate(&a);
            bindArgs(a, p, vMask, r);
            std::vector<uint8_t> kargs;
            size_t ksz = 0;
            jitkcArtifactPackKernargs(art, a, nullptr, 0, &ksz, nullptr);
            kargs.resize(ksz);
            if(jitkcArtifactPackKernargs(art, a, kargs.data(), ksz, &ksz, &d)
               != JITKC_STATUS_SUCCESS)
            {
                std::fprintf(stderr, "pack: %s\n", jitkcDiagMessage(d));
                return 1;
            }
            uint32_t lds;
            if(jitkcArtifactLaunchDims(art, a, mine.grid.data(), mine.block.data(), &lds, &d)
               != JITKC_STATUS_SUCCESS)
            {
                std::fprintf(stderr, "dims: %s\n", jitkcDiagMessage(d));
                return 1;
            }
            mine.run(kargs);
            HIP_OK(hipDeviceSynchronize());
            r.o->down();
            r.l->down();
            size_t probDiff = 0;
            if(haveFly)
            {
                std::vector<uint8_t> mo = r.o->host;
                std::vector<uint8_t> ml = r.l->host;
                HIP_OK(hipMemset(r.o->dev, 0x7b, r.o->host.size()));
                HIP_OK(hipMemset(r.l->dev, 0x7b, r.l->host.size()));
                fly.grid = mine.grid;
                fly.block = mine.block;
                fly.run(kargs); // the same argument block
                HIP_OK(hipDeviceSynchronize());
                r.o->down();
                r.l->down();
                const int showDiff = (std::getenv("JITKC_SDPA_SHOWDIFF") != nullptr)
                                         ? std::atoi(std::getenv("JITKC_SDPA_SHOWDIFF"))
                                         : 0;
                int shown = 0;
                for(size_t i = 0; i < mo.size(); ++i)
                {
                    probDiff += static_cast<size_t>(mo[i] != r.o->host[i]);
                    if(mo[i] != r.o->host[i] && shown < showDiff && (i % r.o->esz()) == 0)
                    {
                        const size_t e = i / r.o->esz();
                        Buf tmp(dt, 1);
                        std::memcpy(tmp.host.data(), &mo[i], r.o->esz());
                        std::printf("        O[%zu] (row %lld col %lld) jitkc %.8g flydsl %.8g\n",
                                    e,
                                    (long long)(e / r.os[1]),
                                    (long long)(e % r.os[1]),
                                    tmp.get(0),
                                    r.o->get(e));
                        ++shown;
                    }
                }
                size_t lseDiff = 0;
                for(size_t i = 0; i < ml.size(); ++i)
                {
                    lseDiff += static_cast<size_t>(ml[i] != r.l->host[i]);
                }
                for(size_t e = 0, shownL = 0; e < ml.size() / 4 && std::cmp_less(shownL, showDiff);
                    ++e)
                {
                    if(std::memcmp(&ml[e * 4], &r.l->host[e * 4], 4) != 0)
                    {
                        float a;
                        float b;
                        std::memcpy(&a, &ml[e * 4], 4);
                        std::memcpy(&b, &r.l->host[e * 4], 4);
                        std::printf("        LSE[%zu] jitkc %.9g flydsl %.9g\n", e, a, b);
                        ++shownL;
                    }
                }
                if(verbose && (lseDiff != 0u))
                {
                    std::printf("        LSE bytes differing: %zu\n", lseDiff);
                }
                probDiff += lseDiff;
                compared += mo.size() + ml.size();
                bitDiffs += probDiff;
                if(probDiff != 0u)
                {
                    diffTags += " " + p.tag;
                }
                r.o->host = mo;
                r.l->host = ml;
            }
            Ref ref;
            reference(p, causal, r, ref);
            double err = 0;
            double errL = 0;
            for(size_t i = 0; i < ref.o.size(); ++i)
            {
                if(ref.wO[i] != 0)
                {
                    const double e = std::fabs(r.o->get(i) - ref.o[i]);
                    err = std::isnan(e) ? 1e30 : std::max(err, e);
                }
            }
            if(p.lse)
            {
                for(size_t i = 0; i < ref.l.size(); ++i)
                {
                    if(ref.wL[i] != 0)
                    {
                        const double got = r.l->get(i);
                        const double want = ref.l[i];
                        double e = std::fabs(got - want);
                        if(std::isinf(want))
                        {
                            e = got == want ? 0 : 1e30;
                        }
                        errL = std::isnan(e) ? 1e30 : std::max(errL, e);
                    }
                }
            }
            for(size_t i = 0; i < ref.o.size(); ++i)
            {
                if((ref.wO[i] == 0) && (r.o->host[i * r.o->esz()] != 0x7b))
                {
                    err = 1e30;
                }
            }
            if(err > worst || errL > worstL)
            {
                worstTag = p.tag;
            }
            if(verbose)
            {
                std::printf("      %-16s d=%d dv=%d O %.2e LSE %.2e diff %zu\n",
                            p.tag.c_str(),
                            p.d,
                            p.dv,
                            err,
                            errL,
                            probDiff);
            }
            worst = std::max(worst, err);
            worstL = std::max(worstL, errL);
            ++nprob;
            jitkcArgsDestroy(a);
        }
        if(nprob != 0u)
        {
            std::string flyStatus = "(no object)";
            if(haveFly && bitDiffs != 0u)
            {
                flyStatus = "DIFFERS in " + std::to_string(bitDiffs) + "/"
                            + std::to_string(compared) + " bytes";
            }
            else if(haveFly)
            {
                flyStatus = "bit-identical";
            }
            const bool ok
                = worst < tolFor(dt) && worstL < 1e-3
                  && (!haveFly || bitDiffs == 0 || (std::getenv("JITKC_ALLOW_DIFF") != nullptr));
            failures += static_cast<int>(!ok);
            std::printf("    %zu problems: ref max|O err| %.2e max|LSE err| %.2e (worst %s); "
                        "flydsl %s%s  %s\n",
                        nprob,
                        worst,
                        worstL,
                        worstTag.c_str(),
                        flyStatus.c_str(),
                        diffTags.c_str(),
                        ok ? "PASS" : "FAIL");
        }
        if(bench)
        {
            const int headDim = sp.geti("head_dim", 128);
            const int dv = sp.geti("head_dim_v", headDim);
            struct Shape
            {
                int b, s, hq, hk;
            };
            std::vector<Shape> shapes = {{.b = 1, .s = 4096, .hq = 32, .hk = 8},
                                         {.b = 2, .s = 4096, .hq = 16, .hk = 16},
                                         {.b = 1, .s = 8192, .hq = 32, .hk = 8},
                                         {.b = 4, .s = 2048, .hq = 32, .hk = 32}};
            if(const char* e = std::getenv("JITKC_SDPA_SHAPES"))
            {
                shapes.clear();
                const std::string s = e;
                size_t pos = 0;
                while(pos < s.size())
                {
                    const size_t semi = s.find(';', pos);
                    const std::string one
                        = s.substr(pos, semi == std::string::npos ? std::string::npos : semi - pos);
                    Shape sh{};
                    std::sscanf(one.c_str(), "%d,%d,%d,%d", &sh.b, &sh.s, &sh.hq, &sh.hk);
                    shapes.push_back(sh);
                    pos = semi == std::string::npos ? s.size() : semi + 1;
                }
            }
            for(const Shape& sh : shapes)
            {
                Prob p;
                p.b = sh.b, p.sq = p.skv = sh.s, p.hq = sh.hq, p.hk = sh.hk, p.hv = sh.hk;
                p.bhsd = false, p.d = headDim, p.dv = dv, p.lse = true, p.br = true;
                if(sp.geti("has_bias", 0) != 0)
                {
                    p.bias = 2, p.biasF32 = dt == "f32";
                }
                if(sp.geti("has_sink", 0) != 0)
                {
                    p.sink = 1;
                }
                if(sp.geti("has_dropout", 0) != 0)
                {
                    p.dropout = 0.1f;
                }
                Run r;
                setup(p, dt, rng, r);
                jitkcArgs_t* a;
                jitkcArgsCreate(&a);
                bindArgs(a, p, vMask, r);
                std::vector<uint8_t> kargs;
                size_t ksz = 0;
                jitkcArtifactPackKernargs(art, a, nullptr, 0, &ksz, nullptr);
                kargs.resize(ksz);
                jitkcArtifactPackKernargs(art, a, kargs.data(), ksz, &ksz, nullptr);
                uint32_t lds;
                jitkcArtifactLaunchDims(art, a, mine.grid.data(), mine.block.data(), &lds, nullptr);
                fly.grid = mine.grid;
                fly.block = mine.block;
                hipEvent_t e0;
                hipEvent_t e1;
                HIP_OK(hipEventCreate(&e0));
                HIP_OK(hipEventCreate(&e1));
                const auto once = [&](const Launch& l, int iters) {
                    HIP_OK(hipEventRecord(e0, nullptr));
                    for(int i = 0; i < iters; ++i)
                    {
                        l.run(kargs);
                    }
                    HIP_OK(hipEventRecord(e1, nullptr));
                    HIP_OK(hipEventSynchronize(e1));
                    float ms = 0;
                    HIP_OK(hipEventElapsedTime(&ms, e0, e1));
                    return double(ms) / iters;
                };
                for(int w = 0; w < 3; ++w)
                {
                    mine.run(kargs);
                    if(haveFly)
                    {
                        fly.run(kargs);
                    }
                }
                HIP_OK(hipDeviceSynchronize());
                std::vector<double> tm;
                std::vector<double> tf;
                const int rounds = (std::getenv("JITKC_SDPA_ROUNDS") != nullptr)
                                       ? std::atoi(std::getenv("JITKC_SDPA_ROUNDS"))
                                       : 9;
                for(int rr = 0; rr < rounds; ++rr)
                {
                    tm.push_back(once(mine, 5));
                    if(haveFly)
                    {
                        tf.push_back(once(fly, 5));
                    }
                }
                const auto median = [](std::vector<double> v) {
                    std::ranges::sort(v);
                    return v[v.size() / 2];
                };
                const double flops = 2.0 * p.b * p.hq * double(p.sq) * p.skv * (headDim + dv)
                                     * (causal ? 0.5 : 1.0);
                const double ms = median(tm);
                std::printf("    bench b=%d s=%d hq=%d hkv=%d: jitkc %.4f ms %.1f TFLOP/s",
                            p.b,
                            p.sq,
                            p.hq,
                            p.hk,
                            ms,
                            flops / ms * 1e-9);
                if(haveFly)
                {
                    const double fms = median(tf);
                    std::printf("  | flydsl %.4f ms %.1f TFLOP/s  speedup %.3fx",
                                fms,
                                flops / fms * 1e-9,
                                fms / ms);
                }
                std::printf("\n");
                std::fflush(stdout);
                (void)hipEventDestroy(e0);
                (void)hipEventDestroy(e1);
                jitkcArgsDestroy(a);
            }
        }
        if(haveFly)
        {
            (void)hipModuleUnload(fly.mod);
        }
        (void)hipModuleUnload(mine.mod);
        jitkcArtifactDestroy(art);
        jitkcKnobsDestroy(kn);
    }
    std::printf("%s\n", (failures != 0) ? "FAILED" : "ALL PASS");
    return static_cast<int>(failures != 0);
}
