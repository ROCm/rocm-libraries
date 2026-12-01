// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// The fusion vocabulary hipDNN's ConvolutionFwd + pointwise graphs need, on both conv kernels
// (conv_fwd_igemm_wmma, conv_fwd_dw_rowtile), through the C API JIT against a CPU reference:
//   - activations with attributes: relu lower/upper clip + slope (constants and by-value params),
//     elu(alpha), gelu (erf form), softplus(beta), swish(beta), sigmoid, tanh, gelu (tanh form);
//   - binary ops with every operand form: constant, by-value scalar param, per-channel tensor
//     bias[k], device scalar s[] (element 0), per-element residual r indexed by several hook
//     coordinates with strides (igemm: {m, k} x {K, 1}; dw: {n, p, q, k} x stride params with a
//     padded channel pitch), and the reversed form (rhs - v);
//   - F2: the M / Q tails exercise the valid predicate of tensor operands.
#include "conv_ref.h"

#include <random>

using namespace jitkc_test;

namespace
{

/// The values a chain reads besides the conv result, per output element.
struct Operands
{
    const Buf* bias = nullptr; // [K] f32
    const Buf* res = nullptr; // residual, dtype of the kernel
    const Buf* dscal = nullptr; // [1] f32
    std::function<size_t(size_t n, size_t p, size_t q, size_t k)> resIndex;
};

struct Chain
{
    const char* name;
    const char* hookOps; // JSON array body for hook y; RES_INDEX is replaced per kernel
    std::function<double(double v, size_t n, size_t p, size_t q, size_t k, const Operands& o)> ref;
    bool usesRes = false;
};

double sigm(double v)
{
    return 1.0 / (1.0 + std::exp(-v));
}

double reluRef(double v, double lo, double hi, double slope)
{
    if(v <= lo)
        return slope * (v - lo) + lo;
    return v >= hi ? hi : v;
}

const std::vector<Chain>& chains()
{
    static const std::vector<Chain> c = {
        {"relu(lo -0.25, hi 0.75, slope 0.1)",
         R"([{"op":"relu","lo":-0.25,"hi":0.75,"slope":0.1}])",
         [](double v, size_t, size_t, size_t, size_t, const Operands&) {
             return reluRef(v, -0.25, 0.75, 0.1);
         }},
        {"bias[k] -> relu(params lo/hi/slope)",
         R"([{"op":"add","rhs":{"param":"bias","index":["k"]}},{"op":"relu","lo":{"param":"lo"},"hi":{"param":"hi"},"slope":{"param":"slope"}}])",
         [](double v, size_t, size_t, size_t, size_t k, const Operands& o) {
             return reluRef(v + o.bias->get(k), 0.1, 1.5, 0.05);
         }},
        {"elu(0.7)",
         R"([{"op":"elu","alpha":0.7}])",
         [](double v, size_t, size_t, size_t, size_t, const Operands&) {
             return v > 0 ? v : 0.7 * (std::exp(v) - 1);
         }},
        {"gelu (erf)",
         R"([{"op":"gelu_erf"}])",
         [](double v, size_t, size_t, size_t, size_t, const Operands&) {
             return 0.5 * v * (1 + std::erf(v / std::sqrt(2.0)));
         }},
        {"softplus(2) -> sub 0.5",
         R"([{"op":"softplus","beta":2.0},{"op":"sub","rhs":0.5}])",
         [](double v, size_t, size_t, size_t, size_t, const Operands&) {
             return std::log1p(std::exp(2 * v)) / 2 - 0.5;
         }},
        {"swish(1.5) -> mul s[0]",
         R"([{"op":"swish","beta":1.5},{"op":"mul","rhs":{"param":"dscal","index":[]}}])",
         [](double v, size_t, size_t, size_t, size_t, const Operands& o) {
             return v * sigm(1.5 * v) * o.dscal->get(0);
         }},
        {"sigmoid -> tanh -> max 0.1",
         R"([{"op":"sigmoid"},{"op":"tanh"},{"op":"max","rhs":0.1}])",
         [](double v, size_t, size_t, size_t, size_t, const Operands&) {
             return std::max(std::tanh(sigm(v)), 0.1);
         }},
        {"gelu (tanh) -> div by param",
         R"([{"op":"gelu_tanh"},{"op":"div","rhs":{"param":"dv"}}])",
         [](double v, size_t, size_t, size_t, size_t, const Operands&) {
             const double t = std::tanh(0.7978845608028654 * (v + 0.044715 * v * v * v));
             return 0.5 * v * (1 + t) / 1.25;
         }},
        {"bias[k] - v (reverse) -> min 2",
         R"([{"op":"sub","rhs":{"param":"bias","index":["k"]},"reverse":true},{"op":"min","rhs":2.0}])",
         [](double v, size_t, size_t, size_t, size_t k, const Operands& o) {
             return std::min(o.bias->get(k) - v, 2.0);
         }},
        {"+ residual[RES] -> relu (conv+add+relu)",
         R"([{"op":"add","rhs":{"param":"res",RES_INDEX}},{"op":"relu"}])",
         [](double v, size_t n, size_t p, size_t q, size_t k, const Operands& o) {
             return std::max(0.0, v + o.res->get(o.resIndex(n, p, q, k)));
         },
         true},
        {"bias[k] -> * residual[RES] -> abs -> neg -> exp",
         R"([{"op":"add","rhs":{"param":"bias","index":["k"]}},{"op":"mul","rhs":{"param":"res",RES_INDEX}},{"op":"abs"},{"op":"neg"},{"op":"exp"}])",
         [](double v, size_t n, size_t p, size_t q, size_t k, const Operands& o) {
             return std::exp(-std::fabs((v + o.bias->get(k)) * o.res->get(o.resIndex(n, p, q, k))));
         },
         true},
    };
    return c;
}

std::string
    request(const Chain& ch, const std::string& dt, const std::string& resIndex, bool strideParams)
{
    std::string ops = ch.hookOps;
    const std::string tok = "RES_INDEX";
    if(auto at = ops.find(tok); at != std::string::npos)
        ops.replace(at, tok.size(), resIndex);
    std::string params
        = R"({"name":"bias","type":"ptr<f32,global>"},{"name":"dscal","type":"ptr<f32,global>"},)"
          R"({"name":"res","type":"ptr<)"
          + dt
          + R"(,global>"},{"name":"lo","type":"f32"},{"name":"hi","type":"f32"},{"name":"slope","type":"f32"},)"
            R"({"name":"dv","type":"f32"})";
    if(strideParams)
        params
            += R"(,{"name":"rs_n","type":"i32"},{"name":"rs_p","type":"i32"},{"name":"rs_q","type":"i32"})";
    return R"({"schema":"jitkc.fusion/v0","params":[)" + params + R"(],"hooks":{"y":)" + ops + "}}";
}

} // namespace

int main(int argc, char** argv)
{
    std::string root = argc > 1 ? argv[1] : "ported/hipdnn";
    std::string target = argc > 2 ? argv[2] : "gfx1151";
    jitkc_context* ctx;
    jitkc_context_create(nullptr, &ctx);
    jitkc_diag* d = nullptr;
    jitkc_kernel* igemm;
    jitkc_kernel* dw;
    if(jitkc_kernel_load_file(
           ctx, (root + "/conv_fwd_igemm_wmma/conv_fwd_igemm_wmma.jitkcd.json").c_str(), &igemm, &d)
           != JITKC_OK
       || jitkc_kernel_load_file(
              ctx, (root + "/conv_fwd_dw_rowtile/conv_fwd_dw_rowtile.jitkcd.json").c_str(), &dw, &d)
              != JITKC_OK)
    {
        std::fprintf(stderr, "load: %s\n", jitkc_diag_message(d));
        return 1;
    }
    // conv_fwd_igemm_wmma is a gfx11-WMMA kernel; on other targets its constraints decline it (checked
    // here with an unfused default compile), so its cases are reported n/a instead of failing.
    bool igemmApplies;
    {
        jitkc_knobs* kn;
        jitkc_knobs_create(igemm, &kn);
        jitkc_artifact* art = nullptr;
        jitkc_diag* dg = nullptr;
        igemmApplies
            = jitkc_compile(ctx, igemm, kn, target.c_str(), nullptr, &art, &dg) == JITKC_OK;
        if(!igemmApplies)
            std::printf("igemm: n/a on %s (%s)\n", target.c_str(), jitkc_diag_message(dg));
        if(art)
            jitkc_artifact_destroy(art);
        jitkc_knobs_destroy(kn);
    }
    std::mt19937 rng(23);
    std::uniform_real_distribution<float> U(-1.f, 1.f);
    int failures = 0, runs = 0;
    // igemm: M = N*P*Q = 2*9*11 = 198 (M tail), K = 40 (N tail with bn 64); dw: Q = 13 (tw 8 tail), P = 15 (th 4 tail).
    const ConvShape gs{2, 9, 11, 32, 40, 3, 3, 1, 1, 1, 1, 1, 1};
    const ConvShape ds{2, 15, 13, 24, 24, 3, 3, 1, 1, 1, 1, 1, 1, 24};
    for(bool isDw : {false, true})
        for(const std::string dt : {"f16", "bf16"})
            for(const Chain& ch : chains())
            {
                if(dt == "bf16" && !ch.usesRes && &ch != &chains()[1])
                    continue; // bf16: the operand-reading chains
                if(!isDw && !igemmApplies)
                    continue;
                const ConvShape& s = isDw ? ds : gs;
                const int P = s.P(), Q = s.Q();
                const int KP = isDw ? s.K + 3
                                    : s.K; // dw residual: padded channel pitch (strides are params)
                Buf x(dt, size_t(s.N) * s.H * s.W * s.C),
                    w(dt, size_t(s.K) * s.R * s.S * (s.C / s.G)), y(dt, size_t(s.N) * P * Q * s.K);
                Buf bias("f32", s.K), dscal("f32", 1), res(dt, size_t(s.N) * P * Q * KP),
                    scale("f32", s.K);
                for(size_t i = 0; i < x.n; ++i)
                    x.set(i, U(rng));
                for(size_t i = 0; i < w.n; ++i)
                    w.set(i, U(rng) * 0.5f);
                for(size_t i = 0; i < bias.n; ++i)
                    bias.set(i, 0.5f * U(rng));
                for(size_t i = 0; i < res.n; ++i)
                    res.set(i, U(rng));
                dscal.set(0, 1.75f);
                for(Buf* b : {&x, &w, &bias, &dscal, &res})
                    b->up();
                HIP_OK(hipMemset(y.dev, 0x7f, y.host.size()));
                Operands o;
                o.bias = &bias;
                o.dscal = &dscal;
                o.res = &res;
                o.resIndex = [&](size_t n, size_t p, size_t q, size_t k) {
                    return ((n * P + p) * Q + q) * KP + k;
                };
                const std::string resIndex
                    = isDw ? R"("index":["n","p","q","k"],"strides":["rs_n","rs_p","rs_q",1])"
                           : R"("index":["m","k"],"strides":["K",1])";
                const std::string req = request(ch, dt, resIndex, isDw);
                ConvRun run;
                std::vector<std::pair<const char*, void*>> ptrs = {{"x", x.dev},
                                                                   {"w", w.dev},
                                                                   {"y", y.dev},
                                                                   {"bias", bias.dev},
                                                                   {"dscal", dscal.dev},
                                                                   {"res", res.dev}};
                std::vector<std::pair<const char*, double>> floats
                    = {{"lo", 0.1}, {"hi", 1.5}, {"slope", 0.05}, {"dv", 1.25}};
                bool built;
                if(isDw)
                    built = run.build(
                        ctx,
                        dw,
                        [&](jitkc_knobs* kn) {
                            jitkc_knobs_set_enum(kn, "dtype", dt.c_str(), nullptr);
                            for(auto [n, v] : {std::pair{"R", 3},
                                               {"S", 3},
                                               {"stride", 1},
                                               {"th", 4},
                                               {"tw", 8},
                                               {"vec", 2}})
                                jitkc_knobs_set_int(kn, n, v, nullptr);
                        },
                        req.c_str(),
                        target,
                        ptrs,
                        {{"N", s.N},
                         {"C", s.C},
                         {"H", s.H},
                         {"W", s.W},
                         {"K", s.K},
                         {"P", P},
                         {"Q", Q},
                         {"pad_h", s.ph},
                         {"pad_w", s.pw},
                         {"stride_h", s.sh},
                         {"stride_w", s.sw},
                         {"dil_h", s.dh},
                         {"dil_w", s.dw},
                         {"rs_n", P * Q * KP},
                         {"rs_p", Q * KP},
                         {"rs_q", KP}},
                        floats);
                else
                    built = run.build(
                        ctx,
                        igemm,
                        [&](jitkc_knobs* kn) {
                            jitkc_knobs_set_enum(kn, "dtype", dt.c_str(), nullptr);
                            for(auto [n, v] : {std::pair{"bm", 64},
                                               {"bn", 64},
                                               {"bk", 32},
                                               {"waves_m", 2},
                                               {"waves_n", 2},
                                               {"vec", 8},
                                               {"swz", 0},
                                               {"epi", 1},
                                               {"wpe", 0}})
                                jitkc_knobs_set_int(kn, n, v, nullptr);
                        },
                        req.c_str(),
                        target,
                        ptrs,
                        {{"N", s.N},      {"C", s.C},         {"D", 1},           {"H", s.H},
                         {"W", s.W},      {"K", s.K},         {"G", s.G},         {"Z", 1},
                         {"P", P},        {"Q", Q},           {"T", 1},           {"R", s.R},
                         {"S", s.S},      {"pad_d", 0},       {"pad_h", s.ph},    {"pad_w", s.pw},
                         {"stride_d", 1}, {"stride_h", s.sh}, {"stride_w", s.sw}, {"dil_d", 1},
                         {"dil_h", s.dh}, {"dil_w", s.dw}},
                        floats);
                ++runs;
                if(!built)
                {
                    ++failures;
                    std::printf(
                        "%-5s %-4s %-44s BUILD FAIL\n", isDw ? "dw" : "igemm", dt.c_str(), ch.name);
                    continue;
                }
                run.launch();
                HIP_OK(hipDeviceSynchronize());
                y.down();
                std::vector<double> ref = convRef(s, x, w, scale, bias, ConvFuse::None);
                for(size_t i = 0; i < ref.size(); ++i)
                {
                    const size_t k = i % s.K, pix = i / s.K, q = pix % Q, p = (pix / Q) % P,
                                 n = pix / (size_t(P) * Q);
                    ref[i] = ch.ref(double(float(ref[i])), n, p, q, k, o);
                }
                const double err = convMaxErr(y, ref);
                const bool ok
                    = convOk(err,
                             dt,
                             root
                                 + (isDw ? "/conv_fwd_dw_rowtile/conv_fwd_dw_rowtile.jitkcd.json"
                                         : "/conv_fwd_igemm_wmma/conv_fwd_igemm_wmma.jitkcd.json"));
                failures += !ok;
                std::printf("%-5s %-4s %-44s compile %6.1f ms  err %.2e  %s\n",
                            isDw ? "dw" : "igemm",
                            dt.c_str(),
                            ch.name,
                            run.compileMs,
                            err,
                            ok ? "PASS" : "FAIL");
            }
    // Malformed requests are refused with a diagnostic, not compiled.
    const char* bad[] = {
        R"({"schema":"jitkc.fusion/v0","params":[{"name":"r","type":"ptr<f16,global>"}],"hooks":{"y":[{"op":"add","rhs":{"param":"r","index":["m","k"]}}]}})",
        R"({"schema":"jitkc.fusion/v0","hooks":{"y":[{"op":"relu","alpha":1.0}]}})",
        R"({"schema":"jitkc.fusion/v0","params":[{"name":"s","type":"ptr<f32,global>"}],"hooks":{"y":[{"op":"elu","alpha":{"param":"s"}}]}})",
        R"({"schema":"jitkc.fusion/v0","params":[{"name":"r","type":"ptr<f16,global>"}],"hooks":{"y":[{"op":"add","rhs":{"param":"r","index":["m","z"],"strides":["K",1]}}]}})",
        R"({"schema":"jitkc.fusion/v0","params":[{"name":"r","type":"ptr<f16,global>"}],"hooks":{"y":[{"op":"add","rhs":{"param":"r","index":["m","k"],"strides":["NOPE",1]}}]}})",
    };
    for(const char* b : bad)
    {
        if(!igemmApplies)
            break; // the requests name igemm's index space; a declined kernel would refuse them for the wrong reason
        jitkc_knobs* kn;
        jitkc_knobs_create(igemm, &kn);
        jitkc_compile_options opts{sizeof(jitkc_compile_options), 0, b};
        jitkc_artifact* art = nullptr;
        jitkc_diag* dg = nullptr;
        const bool refused
            = jitkc_compile(ctx, igemm, kn, target.c_str(), &opts, &art, &dg) != JITKC_OK;
        std::printf("bad request refused: %s (%s)\n",
                    refused ? "yes" : "NO",
                    refused ? jitkc_diag_message(dg) : "");
        failures += !refused;
        ++runs;
        if(art)
            jitkc_artifact_destroy(art);
        jitkc_knobs_destroy(kn);
    }
    std::printf("%d runs, %s\n", runs, failures ? "FAILED" : "ALL PASS");
    return failures != 0;
}
