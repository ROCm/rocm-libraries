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
#include <cctype>
#include <chrono>
#include <cmath>
#include <map>
#include <random>

using namespace jitkc_test;

namespace
{

struct Spec
{
    std::string name;
    std::map<std::string, std::string> knobs;
    int geti(const std::string& k, int d) const
    {
        auto it = knobs.find(k);
        return it == knobs.end() ? d : std::stoi(it->second);
    }
    std::string get(const std::string& k, const std::string& d) const
    {
        auto it = knobs.find(k);
        return it == knobs.end() ? d : it->second;
    }
};

Spec parseSpec(const std::string& s)
{
    Spec sp;
    size_t colon = s.find(':');
    sp.name = colon == std::string::npos ? "" : s.substr(0, colon);
    std::string rest = colon == std::string::npos ? s : s.substr(colon + 1);
    size_t pos = 0;
    while(pos < rest.size())
    {
        size_t comma = rest.find(',', pos);
        std::string kv
            = rest.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        pos = comma == std::string::npos ? rest.size() : comma + 1;
        size_t eq = kv.find('=');
        sp.knobs[kv.substr(0, eq)] = kv.substr(eq + 1);
    }
    return sp;
}

// ---------------------------------------------------------------- Philox4x32-10 (AOTriton)
void philox(uint64_t seed, uint64_t off, uint32_t out[4])
{
    uint32_t c0 = uint32_t(off), c1 = uint32_t(off >> 32), c2 = 0, c3 = 0;
    uint32_t k0 = uint32_t(seed), k1 = uint32_t(seed >> 32);
    for(int r = 0; r < 10; ++r)
    {
        uint32_t p0 = c0, p2 = c2;
        c0 = uint32_t((uint64_t(0xCD9E8D57u) * p2) >> 32) ^ c1 ^ k0;
        c2 = uint32_t((uint64_t(0xD2511F53u) * p0) >> 32) ^ c3 ^ k1;
        c1 = 0xCD9E8D57u * p2;
        c3 = 0xD2511F53u * p0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    out[0] = c0, out[1] = c1, out[2] = c2, out[3] = c3;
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
    Buf *Q = nullptr, *K = nullptr, *V = nullptr, *O = nullptr, *L = nullptr, *B = nullptr,
        *S = nullptr;
    void *seqq = nullptr, *seqkv = nullptr, *offq = nullptr, *offkv = nullptr, *seed = nullptr,
         *off1 = nullptr;
    int64_t qs[3], ks[3], vs[3], os[3], ls[3]; // (batch, seq, head) element strides
    int64_t bs[4] = {0, 0, 0, 0}; // bias: batch, head, query, key
    int32_t flags = 0, threshold = 0, sinkOn = 0, diag = 0, winLo = -(1 << 30);
    float dscale = 1;
    uint64_t seedV = 0, off1V = 0;
    int64_t off2 = 0;
    int totq = 0, totkv = 0;
    ~Run()
    {
        for(Buf* b : {Q, K, V, O, L, B, S})
            delete b;
        for(void* p : {seqq, seqkv, offq, offkv, seed, off1})
            if(p)
                (void)hipFree(p);
    }
};

void* devInts(const std::vector<int32_t>& v)
{
    void* p;
    HIP_OK(hipMalloc(&p, std::max<size_t>(4, v.size() * 4)));
    HIP_OK(hipMemcpy(p, v.data(), v.size() * 4, hipMemcpyHostToDevice));
    return p;
}

void strides3(bool bhsd, int s, int h, int d, int64_t st[3])
{
    if(bhsd)
        st[0] = int64_t(h) * s * d, st[1] = d, st[2] = int64_t(s) * d;
    else
        st[0] = int64_t(s) * h * d, st[1] = int64_t(h) * d, st[2] = d;
}

bool packedMode(Mode m)
{
    return m == PACKED || m == PACKED_LENS || m == PACKED_LENS_QTABLE;
}

void setup(const Prob& p, const std::string& dt, std::mt19937& rng, Run& r)
{
    std::uniform_real_distribution<float> U(-1.f, 1.f);
    const bool packed = packedMode(p.mode);
    if(packed)
    {
        r.totq = *std::max_element(p.offq.begin(), p.offq.end()) + p.sq;
        r.totkv = *std::max_element(p.offkv.begin(), p.offkv.end()) + p.skv;
        r.qs[1] = int64_t(p.hq) * p.d, r.qs[2] = p.d, r.qs[0] = 0;
        r.ks[1] = int64_t(p.hk) * p.d, r.ks[2] = p.d, r.ks[0] = 0;
        r.vs[1] = int64_t(p.hv) * p.dv, r.vs[2] = p.dv, r.vs[0] = 0;
        r.os[1] = int64_t(p.hq) * p.dv, r.os[2] = p.dv, r.os[0] = 0;
        r.ls[0] = 0, r.ls[1] = 1, r.ls[2] = r.totq; // LSE [h, total]
        r.Q = new Buf(dt, size_t(r.totq) * p.hq * p.d);
        r.K = new Buf(dt, size_t(r.totkv) * p.hk * p.d);
        r.V = new Buf(dt, size_t(r.totkv) * p.hv * p.dv);
        r.O = new Buf(dt, size_t(r.totq) * p.hq * p.dv);
        r.L = new Buf("f32", size_t(r.totq) * p.hq);
    }
    else
    {
        strides3(p.bhsd, p.sq, p.hq, p.d, r.qs);
        strides3(p.bhsd, p.skv, p.hk, p.d, r.ks);
        strides3(p.bhsd, p.skv, p.hv, p.dv, r.vs);
        strides3(p.bhsd, p.sq, p.hq, p.dv, r.os);
        r.ls[0] = int64_t(p.hq) * p.sq, r.ls[1] = 1, r.ls[2] = p.sq; // [b, h, sq]
        r.Q = new Buf(dt, size_t(p.b) * p.sq * p.hq * p.d);
        r.K = new Buf(dt, size_t(p.b) * p.skv * p.hk * p.d);
        r.V = new Buf(dt, size_t(p.b) * p.skv * p.hv * p.dv);
        r.O = new Buf(dt, size_t(p.b) * p.sq * p.hq * p.dv);
        r.L = new Buf("f32", size_t(p.b) * p.hq * p.sq);
    }
    for(Buf* b : {r.Q, r.K, r.V})
    {
        for(size_t i = 0; i < b->n; ++i)
            b->set(i, U(rng));
        b->up();
    }
    HIP_OK(hipMemset(r.O->dev, 0x7b, r.O->host.size()));
    HIP_OK(hipMemset(r.L->dev, 0x7b, r.L->host.size()));
    if(p.bias)
    {
        std::string bt = p.biasF32 ? "f32" : dt;
        if(p.bias == 1)
        {
            r.B = new Buf(bt, size_t(p.b) * p.hq * p.sq * p.skv);
            r.bs[0] = int64_t(p.hq) * p.sq * p.skv, r.bs[1] = int64_t(p.sq) * p.skv,
            r.bs[2] = p.skv, r.bs[3] = 1;
        }
        else if(p.bias == 2)
        {
            r.B = new Buf(bt, size_t(p.sq) * p.skv);
            r.bs[0] = 0, r.bs[1] = 0, r.bs[2] = p.skv, r.bs[3] = 1;
        }
        else
        {
            r.B = new Buf(bt, size_t(p.b) * p.hq * p.sq);
            r.bs[0] = int64_t(p.hq) * p.sq, r.bs[1] = p.sq, r.bs[2] = 1, r.bs[3] = 0;
        }
        for(size_t i = 0; i < r.B->n; ++i)
            r.B->set(i, 2.0f * U(rng));
        r.B->up();
    }
    if(p.sink)
    {
        std::string st = p.sink == 1 ? "f32" : p.sink == 2 ? dt : (dt == "bf16" ? "f16" : "bf16");
        r.S = new Buf(st, size_t(p.hq));
        for(int h = 0; h < p.hq; ++h)
            r.S->set(h, h == 0 ? 3.0f : 1.5f * U(rng));
        r.S->up();
        r.sinkOn = p.sink == 1 ? 2 : p.sink == 2 ? 1 : 3;
    }
    if(p.dropout > 0)
    {
        r.seedV = 0x1234567890abcdefull;
        r.off1V = 77;
        r.off2 = 5 + (int64_t(3) << 32);
        double t = (double(p.dropout) - 0.5) * 4294967296.0;
        r.threshold = int32_t(std::max(-2147483648.0, std::min(2147483647.0, std::floor(t))));
        r.dscale = float(1.0 / (1.0 - p.dropout));
        HIP_OK(hipMalloc(&r.seed, 8));
        HIP_OK(hipMalloc(&r.off1, 8));
        HIP_OK(hipMemcpy(r.seed, &r.seedV, 8, hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(r.off1, &r.off1V, 8, hipMemcpyHostToDevice));
    }
    if(p.dropout <= 0 && std::getenv("JITKC_SDPA_KEEPALL"))
        r.threshold = INT32_MIN; // a dropout object run as keep-all (diagnostics)
    const int br = p.br ? 2 : 0;
    if(p.mode == PADDED)
        r.flags = 1 | br;
    if(p.mode == PACKED)
        r.flags = 4 | br;
    if(p.mode == PACKED_LENS)
        r.flags = 1 | 4 | br;
    if(p.mode == PACKED_LENS_QTABLE)
        r.flags = 1 | 4 | 8 | br;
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
void bindArgs(jitkc_args* a, const Prob& p, bool vMask, Run& r)
{
    void* o = r.O->dev;
    auto P = [&](const char* n, const void* v) { jitkc_args_set_ptr(a, n, v ? v : o); };
    auto I = [&](const char* n, int64_t v) { jitkc_args_set_int(a, n, v); };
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
        const int64_t e[4] = {p.b, p.sq, p.hq, p.d};
        for(int i = 0; i < 4; ++i)
            I((std::string(t) + "_e" + std::to_string(i)).c_str(), e[i]);
        const int64_t s[3] = {int64_t(p.sq) * p.hq * p.d, int64_t(p.hq) * p.d, p.d};
        for(int i = 0; i < 3; ++i)
            I((std::string(t) + "_s" + std::to_string(i)).c_str(), s[i]);
    }
    P("Q", r.Q->dev), P("K", r.K->dev), P("V", r.V->dev), P("O", o), P("LSE", p.lse ? r.L->dev : o);
    I("seq_len", p.sq), I("seq_len_kv", p.skv);
    P("SeqLenQ", r.seqq), P("SeqLenKv", r.seqkv), P("BlockTable", nullptr),
        I("varlen_flags", r.flags);
    jitkc_args_set_float(a, "sm_scale", p.scale ? p.scale : 1.0 / std::sqrt(double(p.d)));
    I("num_heads_q", p.hq), I("num_heads_kv", p.hk);
    I("stride_q_n", r.qs[1]), I("stride_kv_n", r.ks[1]), I("lse_on", p.lse ? 1 : 0),
        I("diag_offset", r.diag);
    I("stride_q_b", r.qs[0]), I("stride_q_h", r.qs[2]);
    I("stride_o_b", r.os[0]), I("stride_o_n", r.os[1]), I("stride_o_h", r.os[2]);
    I("stride_kv_b", r.ks[0]), I("stride_kv_h", r.ks[2]), I("window_lo", r.winLo);
    P("Bias", r.B ? r.B->dev : nullptr), I("bias_stride0", r.bs[2]), I("stride_bias_b", r.bs[0]),
        I("stride_bias_h", r.bs[1]);
    I("stride_v_n", r.vs[1]), I("stride_v_b", r.vs[0]), I("stride_v_h", r.vs[2]);
    I("head_dim_qk", vMask ? (p.d | (p.dv << 16)) : p.d);
    P("WsO", nullptr), P("WsLse", nullptr), I("num_splits", 1);
    P("Sink", r.S ? r.S->dev : nullptr), I("sink_stride", 1), I("sink_on", r.sinkOn);
    I("stride_lse_b", r.ls[0]), I("stride_lse_h", r.ls[2]), I("stride_lse_n", r.ls[1]);
    I("stride_bias_k", r.bs[3]), I("bias_f32", p.biasF32 ? 1 : 0);
    P("RowOffQ", r.offq), P("RowOffKv", r.offkv), P("DropoutSeed", r.seed),
        P("DropoutOffset", r.off1);
    I("dropout_offset2_lo", int32_t(uint32_t(r.off2))),
        I("dropout_offset2_hi", int32_t(uint32_t(uint64_t(r.off2) >> 32)));
    I("idropout_p", r.threshold);
    jitkc_args_set_float(a, "dropout_scale", r.dscale);
    I("v_group", p.hq / p.hv);
    I("batch_size", p.b);
}

// ---------------------------------------------------------------- CPU reference (contract)
struct Ref
{
    std::vector<double> O, L;
    std::vector<char> wO, wL;
};

void reference(const Prob& p, bool causal, const Run& r, Ref& ref)
{
    const bool packed = packedMode(p.mode);
    const double scale = p.scale ? p.scale : 1.0 / std::sqrt(double(p.d));
    ref.O.assign(r.O->n, 0.0);
    ref.wO.assign(r.O->n, 0);
    ref.L.assign(r.L->n, 0.0);
    ref.wL.assign(r.L->n, 0);
    const int kg = p.hq / p.hk, vg = p.hq / p.hv;
    std::vector<double> s(std::max(p.skv, 1));
    std::vector<char> keep(std::max(p.skv, 1));
    auto clampL = [](int v, int hi) { return std::max(0, std::min(v, hi)); };
    for(int b = 0; b < p.b; ++b)
    {
        int lenq = p.sq, lenkv = p.skv, slotq = p.sq;
        int64_t tokq = 0, tokkv = 0;
        if(p.mode == PADDED)
            lenq = clampL(p.lq[b], p.sq), lenkv = clampL(p.lkv[b], p.skv);
        if(packed)
        {
            int vq = clampL(p.offq[b + 1] - p.offq[b], p.sq),
                vkv = clampL(p.offkv[b + 1] - p.offkv[b], p.skv);
            tokq = p.offq[b], tokkv = p.offkv[b];
            lenq = slotq = vq, lenkv = vkv;
            if(p.mode != PACKED)
            {
                lenq = clampL(p.lq[b], p.sq), lenkv = clampL(p.lkv[b], p.skv);
                if(p.mode == PACKED_LENS_QTABLE)
                    lenq = vq;
                slotq = lenq;
            }
        }
        const int align = p.br ? lenkv - lenq : 0;
        for(int h = 0; h < p.hq; ++h)
        {
            const int kh = h / kg, vh = h / vg;
            for(int i = 0; i < slotq; ++i)
            {
                const int64_t lidx = b * r.ls[0] + (tokq + i) * r.ls[1] + h * r.ls[2];
                const int64_t obase = b * r.os[0] + (tokq + i) * r.os[1] + h * r.os[2];
                if(i >= lenq)
                {
                    for(int c = 0; c < p.dv; ++c)
                        ref.O[obase + c] = 0, ref.wO[obase + c] = 1;
                    if(p.lse)
                        ref.L[lidx] = -INFINITY, ref.wL[lidx] = 1;
                    continue;
                }
                double mx = -INFINITY;
                for(int j = 0; j < lenkv; ++j)
                {
                    bool masked
                        = causal
                          && ((j > i + align + p.right) || (p.left >= 0 && j < i + align - p.left));
                    double acc = 0;
                    for(int c = 0; c < p.d; ++c)
                        acc += double(
                                   r.Q->get(b * r.qs[0] + (tokq + i) * r.qs[1] + h * r.qs[2] + c))
                               * r.K->get(b * r.ks[0] + (tokkv + j) * r.ks[1] + kh * r.ks[2] + c);
                    double v = acc * scale;
                    if(p.bias)
                        v += r.B->get(b * r.bs[0] + h * r.bs[1] + int64_t(i) * r.bs[2]
                                      + j * r.bs[3]);
                    s[j] = masked ? -INFINITY : v;
                    mx = std::max(mx, s[j]);
                    keep[j] = 1;
                    if(p.dropout > 0)
                    {
                        uint64_t stride = (uint64_t(p.skv) + 3) / 4;
                        uint64_t off = r.off1V + uint64_t(r.off2)
                                       + ((uint64_t(b) * p.hq + h) * p.sq + i) * stride + j / 4;
                        uint32_t w[4];
                        philox(r.seedV, off, w);
                        keep[j] = int32_t(w[j % 4]) > r.threshold;
                    }
                }
                double sinkv = p.sink ? double(r.S->get(h)) : -INFINITY;
                double m = std::max(mx, sinkv);
                if(m == -INFINITY || mx == -INFINITY)
                {
                    for(int c = 0; c < p.dv; ++c)
                        ref.O[obase + c] = 0, ref.wO[obase + c] = 1;
                    if(p.lse)
                        ref.L[lidx] = p.sink ? sinkv : -INFINITY, ref.wL[lidx] = 1;
                    continue;
                }
                double l = 0;
                for(int j = 0; j < lenkv; ++j)
                    l += s[j] = std::exp(s[j] - m);
                if(p.sink)
                    l += std::exp(sinkv - m);
                if(p.lse)
                    ref.L[lidx] = m + std::log(l), ref.wL[lidx] = 1;
                for(int c = 0; c < p.dv; ++c)
                {
                    double acc = 0;
                    for(int j = 0; j < lenkv; ++j)
                        if(s[j] != 0 && keep[j])
                            acc += s[j]
                                   * r.V->get(b * r.vs[0] + (tokkv + j) * r.vs[1] + vh * r.vs[2]
                                              + c);
                    ref.O[obase + c] = acc / l * (p.dropout > 0 ? 1.0 / (1.0 - p.dropout) : 1.0);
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
    uint32_t grid[3]{1, 1, 1}, block[3]{1, 1, 1};
    void run(std::vector<uint8_t>& kargs) const
    {
        size_t ks = kargs.size();
        void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER,
                       kargs.data(),
                       HIP_LAUNCH_PARAM_BUFFER_SIZE,
                       &ks,
                       HIP_LAUNCH_PARAM_END};
        HIP_OK(hipModuleLaunchKernel(
            fn, grid[0], grid[1], grid[2], block[0], block[1], block[2], 0, nullptr, nullptr, cfg));
    }
};

bool loadFile(const std::string& path, std::vector<char>& blob)
{
    FILE* f = std::fopen(path.c_str(), "rb");
    if(!f)
        return false;
    char buf[65536];
    size_t n;
    while((n = std::fread(buf, 1, sizeof buf, f)) > 0)
        blob.insert(blob.end(), buf, buf + n);
    std::fclose(f);
    return true;
}

// FlyDSL's layout (generators/_sdpa_cdna_build.py _signature(_PARAMS["generic"])): 70 arguments, 932 bytes.
const uint32_t kFlyOffsets[70]
    = {0,   8,   48,  56,  96,  104, 144, 152, 192, 200, 240, 244, 248, 256, 296, 304, 344, 352,
       392, 396, 400, 404, 408, 412, 416, 420, 424, 428, 432, 436, 440, 444, 448, 452, 456, 464,
       504, 508, 512, 516, 520, 524, 528, 536, 544, 584, 592, 632, 640, 648, 688, 692, 696, 700,
       704, 708, 712, 720, 728, 768, 776, 816, 824, 864, 872, 912, 916, 920, 924, 928};

std::vector<Prob> problemsFor(const Spec& sp)
{
    const int hd = sp.geti("head_dim", 128);
    const int hdv = sp.geti("head_dim_v", hd);
    const bool qkm = sp.geti("qk_mask", 0) == 1, vMask = sp.geti("v_mask", 0) == 1;
    const bool causal = sp.geti("causal", 0) == 1;
    const bool bias = sp.geti("has_bias", 0) == 1, kstr = sp.geti("bias_kstrided", 0) == 1;
    const bool sink = sp.geti("has_sink", 0) == 1, drop = sp.geti("has_dropout", 0) == 1;
    const bool f32 = sp.get("dtype", "bf16") == "f32";
    const int kvAlign = sp.geti("kv_align", 0);
    // V with heads (and strides) of its own only on the objects that read V through them.
    const bool vOwn = qkm || hdv != hd;
    std::vector<std::pair<int, int>> widths;
    if(!qkm)
        widths = {{hd, hdv}};
    else if(vMask)
        widths = {{hd, hd - 24}, {hd - 16, hd}};
    else if(hdv == hd)
        widths = {{hd, hd}, {hd - 24, hd - 24}};
    else
        widths = {{hd, hdv}, {hd - 24, hdv}};
    std::vector<Prob> out;
    int k = 0;
    // A vectorized bias reads keys in runs of 4: the launch's key length a multiple of 4.
    auto fixKv = [&](int skv) { return bias && !kstr ? (skv + 3) / 4 * 4 : skv; };
    for(auto [d, dv] : widths)
    {
        auto add = [&](Prob p, const std::string& tag) {
            p.d = d, p.dv = dv, p.tag = tag;
            if(!vOwn)
                p.hv = p.hk;
            if(bias)
            {
                p.bias = kstr ? 1 + (k % 3) : 1 + (k % 2);
                p.biasF32 = kstr && (f32 || k % 2 == 1);
            }
            if(sink)
                p.sink = 1 + (k % 3);
            if(drop && !std::getenv("JITKC_SDPA_NODROP"))
                p.dropout = k % 2 ? 0.3f : 0.15f;
            ++k;
            out.push_back(p);
        };
        Prob p;
        if(kvAlign)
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
    return dt == "f16" ? 4e-3 : dt == "bf16" ? 2.5e-2 : 2e-5;
}

} // namespace

int main(int argc, char** argv)
{
    if(argc < 4)
    {
        std::fprintf(stderr, "usage: %s <kernels dir> <target> <name:knob=v,...>...\n", argv[0]);
        return 2;
    }
    std::string root = argv[1], target = argv[2];
    const char* flyDir = std::getenv("JITKC_FLY_DIR");
    const bool bench
        = std::getenv("JITKC_SDPA_BENCH") && std::string(std::getenv("JITKC_SDPA_BENCH")) == "1";
    const bool noCheck = std::getenv("JITKC_SDPA_NOCHECK") != nullptr;
    const bool verbose = std::getenv("JITKC_SDPA_VERBOSE") != nullptr;
    jitkc_context* ctx;
    jitkc_context_create(nullptr, &ctx);
    jitkc_diag* d = nullptr;
    jitkc_kernel* kern = nullptr;
    if(jitkc_kernel_load_file(
           ctx, (root + "/fwd_prefill_flydsl/flydsl_sdpa_cdna.jitkcd.json").c_str(), &kern, &d)
       != JITKC_OK)
    {
        std::fprintf(stderr, "load: %s\n", jitkc_diag_message(d));
        return 1;
    }
    std::mt19937 rng(11);
    int failures = 0;
    for(int ai = 3; ai < argc; ++ai)
    {
        Spec sp = parseSpec(argv[ai]);
        std::string dt = sp.get("dtype", "bf16");
        jitkc_knobs* kn;
        jitkc_knobs_create(kern, &kn);
        for(auto& [k, v] : sp.knobs)
        {
            const bool num
                = !v.empty() && (std::isdigit(static_cast<unsigned char>(v[0])) || v[0] == '-');
            jitkc_status s = num ? jitkc_knobs_set_int(kn, k.c_str(), std::stoi(v), &d)
                                 : jitkc_knobs_set_enum(kn, k.c_str(), v.c_str(), &d);
            if(s != JITKC_OK)
            {
                std::fprintf(stderr, "knob %s: %s\n", k.c_str(), jitkc_diag_message(d));
                return 1;
            }
        }
        jitkc_compile_options opts{sizeof(jitkc_compile_options), 0, nullptr};
        jitkc_artifact* art = nullptr;
        auto t0 = std::chrono::steady_clock::now();
        if(jitkc_compile(ctx, kern, kn, target.c_str(), &opts, &art, &d) != JITKC_OK)
        {
            std::fprintf(stderr, "compile %s: %s\n", argv[ai], jitkc_diag_message(d));
            failures++;
            continue;
        }
        double cms
            = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                  .count();
        uint32_t offs[80];
        size_t nargs = 0;
        jitkc_artifact_arg_offsets(art, offs, 80, &nargs);
        bool abi = nargs == 70 && std::equal(offs, offs + 70, kFlyOffsets);
        std::printf("%-72s compile %5.0f ms  abi %s\n",
                    sp.name.c_str(),
                    cms,
                    abi ? "= flydsl" : "MISMATCH");
        failures += !abi;

        Launch fly;
        bool haveFly = false;
        if(flyDir && !sp.name.empty())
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
            jitkc_artifact_code_object(art, &co, &sz);
            HIP_OK(hipModuleLoadData(&mine.mod, co));
            HIP_OK(hipModuleGetFunction(&mine.fn, mine.mod, jitkc_artifact_symbol(art)));
        }
        // Self-checks (run-to-run determinism): JITKC_SDPA_SELF=fly launches the FlyDSL object on both
        // sides, =jitkc the jitkc one.
        if(const char* self = std::getenv("JITKC_SDPA_SELF"); self && haveFly)
        {
            if(std::string(self) == "fly")
                mine.fn = fly.fn;
            else
                fly.fn = mine.fn;
        }
        const bool causal = sp.geti("causal", 0) == 1;
        const bool vMask = sp.geti("v_mask", 0) == 1;
        double worst = 0, worstL = 0;
        size_t bitDiffs = 0, compared = 0, nprob = 0;
        std::string worstTag, diffTags;
        for(const Prob& p : noCheck ? std::vector<Prob>{} : problemsFor(sp))
        {
            Run r;
            setup(p, dt, rng, r);
            jitkc_args* a;
            jitkc_args_create(&a);
            bindArgs(a, p, vMask, r);
            std::vector<uint8_t> kargs;
            size_t ksz = 0;
            jitkc_artifact_pack_kernargs(art, a, nullptr, 0, &ksz, nullptr);
            kargs.resize(ksz);
            if(jitkc_artifact_pack_kernargs(art, a, kargs.data(), ksz, &ksz, &d) != JITKC_OK)
            {
                std::fprintf(stderr, "pack: %s\n", jitkc_diag_message(d));
                return 1;
            }
            uint32_t lds;
            if(jitkc_artifact_launch_dims(art, a, mine.grid, mine.block, &lds, &d) != JITKC_OK)
            {
                std::fprintf(stderr, "dims: %s\n", jitkc_diag_message(d));
                return 1;
            }
            mine.run(kargs);
            HIP_OK(hipDeviceSynchronize());
            r.O->down();
            r.L->down();
            size_t probDiff = 0;
            if(haveFly)
            {
                std::vector<uint8_t> mo = r.O->host, ml = r.L->host;
                HIP_OK(hipMemset(r.O->dev, 0x7b, r.O->host.size()));
                HIP_OK(hipMemset(r.L->dev, 0x7b, r.L->host.size()));
                std::copy(mine.grid, mine.grid + 3, fly.grid);
                std::copy(mine.block, mine.block + 3, fly.block);
                fly.run(kargs); // the same argument block
                HIP_OK(hipDeviceSynchronize());
                r.O->down();
                r.L->down();
                const int showDiff = std::getenv("JITKC_SDPA_SHOWDIFF")
                                         ? std::atoi(std::getenv("JITKC_SDPA_SHOWDIFF"))
                                         : 0;
                int shown = 0;
                for(size_t i = 0; i < mo.size(); ++i)
                {
                    probDiff += mo[i] != r.O->host[i];
                    if(mo[i] != r.O->host[i] && shown < showDiff && (i % r.O->esz()) == 0)
                    {
                        const size_t e = i / r.O->esz();
                        Buf tmp(dt, 1);
                        std::memcpy(tmp.host.data(), &mo[i], r.O->esz());
                        std::printf("        O[%zu] (row %lld col %lld) jitkc %.8g flydsl %.8g\n",
                                    e,
                                    (long long)(e / r.os[1]),
                                    (long long)(e % r.os[1]),
                                    tmp.get(0),
                                    r.O->get(e));
                        ++shown;
                    }
                }
                size_t lseDiff = 0;
                for(size_t i = 0; i < ml.size(); ++i)
                    lseDiff += ml[i] != r.L->host[i];
                for(size_t e = 0, shownL = 0; e < ml.size() / 4 && shownL < size_t(showDiff); ++e)
                    if(std::memcmp(&ml[e * 4], &r.L->host[e * 4], 4) != 0)
                    {
                        float a, b;
                        std::memcpy(&a, &ml[e * 4], 4);
                        std::memcpy(&b, &r.L->host[e * 4], 4);
                        std::printf("        LSE[%zu] jitkc %.9g flydsl %.9g\n", e, a, b);
                        ++shownL;
                    }
                if(verbose && lseDiff)
                    std::printf("        LSE bytes differing: %zu\n", lseDiff);
                probDiff += lseDiff;
                compared += mo.size() + ml.size();
                bitDiffs += probDiff;
                if(probDiff)
                    diffTags += " " + p.tag;
                r.O->host = mo;
                r.L->host = ml;
            }
            Ref ref;
            reference(p, causal, r, ref);
            double err = 0, errL = 0;
            for(size_t i = 0; i < ref.O.size(); ++i)
                if(ref.wO[i])
                {
                    double e = std::fabs(r.O->get(i) - ref.O[i]);
                    err = std::isnan(e) ? 1e30 : std::max(err, e);
                }
            if(p.lse)
                for(size_t i = 0; i < ref.L.size(); ++i)
                    if(ref.wL[i])
                    {
                        double got = r.L->get(i), want = ref.L[i];
                        double e
                            = std::isinf(want) ? (got == want ? 0 : 1e30) : std::fabs(got - want);
                        errL = std::isnan(e) ? 1e30 : std::max(errL, e);
                    }
            for(size_t i = 0; i < ref.O.size(); ++i)
                if(!ref.wO[i] && (r.O->host[i * r.O->esz()] != 0x7b))
                    err = 1e30;
            if(err > worst || errL > worstL)
                worstTag = p.tag;
            if(verbose)
                std::printf("      %-16s d=%d dv=%d O %.2e LSE %.2e diff %zu\n",
                            p.tag.c_str(),
                            p.d,
                            p.dv,
                            err,
                            errL,
                            probDiff);
            worst = std::max(worst, err);
            worstL = std::max(worstL, errL);
            ++nprob;
            jitkc_args_destroy(a);
        }
        if(nprob)
        {
            bool ok = worst < tolFor(dt) && worstL < 1e-3
                      && (!haveFly || bitDiffs == 0 || std::getenv("JITKC_ALLOW_DIFF"));
            failures += !ok;
            std::printf("    %zu problems: ref max|O err| %.2e max|LSE err| %.2e (worst %s); "
                        "flydsl %s%s  %s\n",
                        nprob,
                        worst,
                        worstL,
                        worstTag.c_str(),
                        haveFly ? (bitDiffs ? ("DIFFERS in " + std::to_string(bitDiffs) + "/"
                                               + std::to_string(compared) + " bytes")
                                                  .c_str()
                                            : "bit-identical")
                                : "(no object)",
                        diffTags.c_str(),
                        ok ? "PASS" : "FAIL");
        }
        if(bench)
        {
            const int D = sp.geti("head_dim", 128);
            const int DV = sp.geti("head_dim_v", D);
            const bool vOwn = sp.geti("qk_mask", 0) == 1 || DV != D;
            struct Shape
            {
                int b, s, hq, hk;
            };
            std::vector<Shape> shapes
                = {{1, 4096, 32, 8}, {2, 4096, 16, 16}, {1, 8192, 32, 8}, {4, 2048, 32, 32}};
            if(const char* e = std::getenv("JITKC_SDPA_SHAPES"))
            {
                shapes.clear();
                std::string s = e;
                size_t pos = 0;
                while(pos < s.size())
                {
                    size_t semi = s.find(';', pos);
                    std::string one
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
                p.b = sh.b, p.sq = p.skv = sh.s, p.hq = sh.hq, p.hk = sh.hk,
                p.hv = vOwn ? sh.hk : sh.hk;
                p.bhsd = false, p.d = D, p.dv = DV, p.lse = true, p.br = true;
                if(sp.geti("has_bias", 0))
                    p.bias = 2, p.biasF32 = dt == "f32";
                if(sp.geti("has_sink", 0))
                    p.sink = 1;
                if(sp.geti("has_dropout", 0))
                    p.dropout = 0.1f;
                Run r;
                setup(p, dt, rng, r);
                jitkc_args* a;
                jitkc_args_create(&a);
                bindArgs(a, p, vMask, r);
                std::vector<uint8_t> kargs;
                size_t ksz = 0;
                jitkc_artifact_pack_kernargs(art, a, nullptr, 0, &ksz, nullptr);
                kargs.resize(ksz);
                jitkc_artifact_pack_kernargs(art, a, kargs.data(), ksz, &ksz, nullptr);
                uint32_t lds;
                jitkc_artifact_launch_dims(art, a, mine.grid, mine.block, &lds, nullptr);
                std::copy(mine.grid, mine.grid + 3, fly.grid);
                std::copy(mine.block, mine.block + 3, fly.block);
                hipEvent_t e0, e1;
                HIP_OK(hipEventCreate(&e0));
                HIP_OK(hipEventCreate(&e1));
                auto once = [&](const Launch& L, int iters) {
                    HIP_OK(hipEventRecord(e0, nullptr));
                    for(int i = 0; i < iters; ++i)
                        L.run(kargs);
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
                        fly.run(kargs);
                }
                HIP_OK(hipDeviceSynchronize());
                std::vector<double> tm, tf;
                const int rounds = std::getenv("JITKC_SDPA_ROUNDS")
                                       ? std::atoi(std::getenv("JITKC_SDPA_ROUNDS"))
                                       : 9;
                for(int rr = 0; rr < rounds; ++rr)
                {
                    tm.push_back(once(mine, 5));
                    if(haveFly)
                        tf.push_back(once(fly, 5));
                }
                auto median = [](std::vector<double> v) {
                    std::sort(v.begin(), v.end());
                    return v[v.size() / 2];
                };
                double flops
                    = 2.0 * p.b * p.hq * double(p.sq) * p.skv * (D + DV) * (causal ? 0.5 : 1.0);
                double ms = median(tm);
                std::printf("    bench b=%d s=%d hq=%d hkv=%d: jitkc %.4f ms %.1f TFLOP/s",
                            p.b,
                            p.sq,
                            p.hq,
                            p.hk,
                            ms,
                            flops / ms * 1e-9);
                if(haveFly)
                {
                    double fms = median(tf);
                    std::printf("  | flydsl %.4f ms %.1f TFLOP/s  speedup %.3fx",
                                fms,
                                flops / fms * 1e-9,
                                fms / ms);
                }
                std::printf("\n");
                std::fflush(stdout);
                (void)hipEventDestroy(e0);
                (void)hipEventDestroy(e1);
                jitkc_args_destroy(a);
            }
        }
        if(haveFly)
            (void)hipModuleUnload(fly.mod);
        (void)hipModuleUnload(mine.mod);
        jitkc_artifact_destroy(art);
        jitkc_knobs_destroy(kn);
    }
    std::printf("%s\n", failures ? "FAILED" : "ALL PASS");
    return failures != 0;
}
