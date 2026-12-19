// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// The fusion vocabulary hipDNN's ConvolutionFwd + pointwise graphs need, on both conv kernels
// (conv_igemm_fwd on the target's matrix atom, conv_depthwise_valu_fwd rowtile), through the C API JIT
// against a CPU reference:
//   - activations with attributes: relu lower/upper clip + slope (constants and by-value params),
//     elu(alpha), gelu (erf form), softplus(beta), swish(beta), sigmoid, tanh, gelu (tanh form);
//   - binary ops with every operand form: constant, by-value scalar param, per-channel tensor
//     bias[k], device scalar s[] (element 0), per-element residual r indexed by several hook
//     coordinates with strides ({n, p, q, k} x stride params with a padded channel pitch: i64 on
//     igemm's hook, i32 on dw's), and the reversed form (rhs - v);
//   - F2: the M / Q tails exercise the valid predicate of tensor operands.
#include "conv_ref.h"

#include <array>
#include <cstdio>
#include <exception>
#include <numbers>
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
    {
        return slope * (v - lo) + lo;
    }
    return v >= hi ? hi : v;
}

const std::vector<Chain>& chains()
{
    static const std::vector<Chain> s_c = {
        {.name = "relu(lo -0.25, hi 0.75, slope 0.1)",
         .hookOps = R"([{"op":"relu","lo":-0.25,"hi":0.75,"slope":0.1}])",
         .ref =
             [](double v, size_t, size_t, size_t, size_t, const Operands&) {
                 return reluRef(v, -0.25, 0.75, 0.1);
             }},
        {.name = "bias[k] -> relu(params lo/hi/slope)",
         .hookOps
         = R"([{"op":"add","rhs":{"param":"bias","index":["k"]}},{"op":"relu","lo":{"param":"lo"},"hi":{"param":"hi"},"slope":{"param":"slope"}}])",
         .ref =
             [](double v, size_t, size_t, size_t, size_t k, const Operands& o) {
                 return reluRef(v + o.bias->get(k), 0.1, 1.5, 0.05);
             }},
        {.name = "elu(0.7)",
         .hookOps = R"([{"op":"elu","alpha":0.7}])",
         .ref =
             [](double v, size_t, size_t, size_t, size_t, const Operands&) {
                 return v > 0 ? v : 0.7 * (std::exp(v) - 1);
             }},
        {.name = "gelu (erf)",
         .hookOps = R"([{"op":"gelu_erf"}])",
         .ref =
             [](double v, size_t, size_t, size_t, size_t, const Operands&) {
                 return 0.5 * v * (1 + std::erf(v / std::numbers::sqrt2));
             }},
        {.name = "softplus(2) -> sub 0.5",
         .hookOps = R"([{"op":"softplus","beta":2.0},{"op":"sub","rhs":0.5}])",
         .ref =
             [](double v, size_t, size_t, size_t, size_t, const Operands&) {
                 return std::log1p(std::exp(2 * v)) / 2 - 0.5;
             }},
        {.name = "swish(1.5) -> mul s[0]",
         .hookOps
         = R"([{"op":"swish","beta":1.5},{"op":"mul","rhs":{"param":"dscal","index":[]}}])",
         .ref =
             [](double v, size_t, size_t, size_t, size_t, const Operands& o) {
                 return v * sigm(1.5 * v) * o.dscal->get(0);
             }},
        {.name = "sigmoid -> tanh -> max 0.1",
         .hookOps = R"([{"op":"sigmoid"},{"op":"tanh"},{"op":"max","rhs":0.1}])",
         .ref =
             [](double v, size_t, size_t, size_t, size_t, const Operands&) {
                 return std::max(std::tanh(sigm(v)), 0.1);
             }},
        {.name = "gelu (tanh) -> div by param",
         .hookOps = R"([{"op":"gelu_tanh"},{"op":"div","rhs":{"param":"dv"}}])",
         .ref =
             [](double v, size_t, size_t, size_t, size_t, const Operands&) {
                 const double t = std::tanh(0.7978845608028654 * (v + 0.044715 * v * v * v));
                 return 0.5 * v * (1 + t) / 1.25;
             }},
        {.name = "bias[k] - v (reverse) -> min 2",
         .hookOps
         = R"([{"op":"sub","rhs":{"param":"bias","index":["k"]},"reverse":true},{"op":"min","rhs":2.0}])",
         .ref =
             [](double v, size_t, size_t, size_t, size_t k, const Operands& o) {
                 return std::min(o.bias->get(k) - v, 2.0);
             }},
        {.name = "+ residual[RES] -> relu (conv+add+relu)",
         .hookOps = R"([{"op":"add","rhs":{"param":"res",RES_INDEX}},{"op":"relu"}])",
         .ref =
             [](double v, size_t n, size_t p, size_t q, size_t k, const Operands& o) {
                 return std::max(0.0, v + o.res->get(o.resIndex(n, p, q, k)));
             },
         .usesRes = true},
        {.name = "bias[k] -> * residual[RES] -> abs -> neg -> exp",
         .hookOps
         = R"([{"op":"add","rhs":{"param":"bias","index":["k"]}},{"op":"mul","rhs":{"param":"res",RES_INDEX}},{"op":"abs"},{"op":"neg"},{"op":"exp"}])",
         .ref =
             [](double v, size_t n, size_t p, size_t q, size_t k, const Operands& o) {
                 return std::exp(
                     -std::fabs((v + o.bias->get(k)) * o.res->get(o.resIndex(n, p, q, k))));
             },
         .usesRes = true},
    };
    return s_c;
}

std::string request(const Chain& ch,
                    const std::string& dt,
                    const std::string& resIndex,
                    const std::string& strideType)
{
    std::string ops = ch.hookOps;
    const std::string tok = "RES_INDEX";
    if(const auto at = ops.find(tok); at != std::string::npos)
    {
        ops.replace(at, tok.size(), resIndex);
    }
    std::string params
        = R"({"name":"bias","type":"ptr<f32,global>"},{"name":"dscal","type":"ptr<f32,global>"},)"
          R"({"name":"res","type":"ptr<)"
          + dt
          + R"(,global>"},{"name":"lo","type":"f32"},{"name":"hi","type":"f32"},{"name":"slope","type":"f32"},)"
            R"({"name":"dv","type":"f32"})";
    for(const char* name : {"rs_n", "rs_p", "rs_q"})
    {
        params += std::string(R"(,{"name":")") + name + R"(","type":")" + strideType + R"("})";
    }
    return R"({"schema":"jitkc.fusion/v0","params":[)" + params + R"(],"hooks":{"y":)" + ops + "}}";
}

int runTest(int argc, char** argv)
{
    const std::string root = argc > 1 ? argv[1] : "src/engines/jitkc/conv";
    const std::string target = argc > 2 ? argv[2] : "gfx1151";
    jitkcContext_t* ctx;
    jitkcContextCreate(nullptr, &ctx);
    requireJit(ctx, "test_conv_fusion_ops");
    jitkcDiag_t* d = nullptr;
    jitkcKernel_t* igemm;
    jitkcKernel_t* dw;
    if(jitkcKernelLoadFile(
           ctx, (root + "/igemm/kernels/conv_igemm/conv_igemm_fwd.jitkcd.json").c_str(), &igemm, &d)
           != JITKC_STATUS_SUCCESS
       || jitkcKernelLoadFile(
              ctx,
              (root
               + "/depthwise/kernels/conv_depthwise_valu_fwd/conv_depthwise_valu_fwd.jitkcd.json")
                  .c_str(),
              &dw,
              &d)
              != JITKC_STATUS_SUCCESS)
    {
        std::fprintf(stderr, "load: %s\n", jitkcDiagMessage(d));
        return 1;
    }
    // conv_igemm_fwd's 64 x 64 x 32 tile (2 x 2 waves on a matrix atom; the FMA micro-tiles take no wave
    // grid), on the first of wmma (gfx11 / gfx12), mfma16 (CDNA) and fma (every target) whose unfused
    // compile succeeds. An atom the target lacks declines (UNSUPPORTED) and the next is tried; any other
    // status fails, and so does no atom compiling (fma serves every target).
    std::string igemmAtom;
    int failures = 0;
    const auto igemmKnobs = [&](jitkcKnobs_t* kn, const std::string& dt, const std::string& atom) {
        KNOB_OK(jitkcKnobsSetEnum(kn, "dtype", dt.c_str(), nullptr));
        KNOB_OK(jitkcKnobsSetEnum(kn, "atom", atom.c_str(), nullptr));
        const int waves = atom == "fma" ? 0 : 2;
        for(auto [n, v] : {std::pair{"bm", 64},
                           {"bn", 64},
                           {"bk", 32},
                           {"wm", waves},
                           {"wn", waves},
                           {"vec", 8},
                           {"swz", 0}})
        {
            KNOB_OK(jitkcKnobsSetInt(kn, n, v, nullptr));
        }
    };
    for(const char* atom : {"wmma", "mfma16", "fma"})
    {
        jitkcKnobs_t* kn;
        jitkcKnobsCreate(igemm, &kn);
        igemmKnobs(kn, "f16", atom);
        jitkcArtifact_t* art = nullptr;
        jitkcDiag_t* dg = nullptr;
        const jitkcStatus_t st = jitkcCompile(ctx, igemm, kn, target.c_str(), nullptr, &art, &dg);
        const bool compiled = st == JITKC_STATUS_SUCCESS;
        if(!compiled && st != JITKC_STATUS_UNSUPPORTED)
        {
            std::printf("igemm: FAIL, the default %s compile on %s: %s\n",
                        atom,
                        target.c_str(),
                        (dg != nullptr) ? jitkcDiagMessage(dg) : "");
            ++failures;
        }
        if(art != nullptr)
        {
            jitkcArtifactDestroy(art);
        }
        jitkcDiagDestroy(dg);
        jitkcKnobsDestroy(kn);
        if(compiled)
        {
            igemmAtom = atom;
            break;
        }
    }
    const bool igemmApplies = !igemmAtom.empty();
    if(!igemmApplies)
    {
        std::printf("igemm: FAIL, no atom compiles on %s (fma serves every target)\n",
                    target.c_str());
        ++failures;
    }
    else
    {
        std::printf("igemm: atom %s on %s\n", igemmAtom.c_str(), target.c_str());
    }
    std::mt19937 rng(23);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    int runs = 0;
    // igemm: M = N*P*Q = 2*9*11 = 198 (M tail), K = 40 (N tail with bn 64); dw: Q = 13 (tw 8 tail), P = 15 (th 4 tail).
    const ConvShape gs{.n = 2,
                       .h = 9,
                       .w = 11,
                       .c = 32,
                       .k = 40,
                       .r = 3,
                       .s = 3,
                       .sh = 1,
                       .sw = 1,
                       .ph = 1,
                       .pw = 1,
                       .dh = 1,
                       .dw = 1};
    const ConvShape ds{.n = 2,
                       .h = 15,
                       .w = 13,
                       .c = 24,
                       .k = 24,
                       .r = 3,
                       .s = 3,
                       .sh = 1,
                       .sw = 1,
                       .ph = 1,
                       .pw = 1,
                       .dh = 1,
                       .dw = 1,
                       .g = 24};
    for(const bool isDw : {false, true})
    {
        for(const std::string dt : {"f16", "bf16"})
        {
            for(const Chain& ch : chains())
            {
                if(dt == "bf16" && !ch.usesRes && &ch != &chains()[1])
                {
                    continue; // bf16: the operand-reading chains
                }
                if(!isDw && !igemmApplies)
                {
                    continue;
                }
                const ConvShape& s = isDw ? ds : gs;
                const int outP = s.p();
                const int outQ = s.q();
                const int kPitch = s.k + 3; // residual: padded channel pitch (strides are params)
                Buf x(dt, size_t(s.n) * s.h * s.w * s.c);
                Buf w(dt, size_t(s.k) * s.r * s.s * (s.c / s.g));
                Buf y(dt, size_t(s.n) * outP * outQ * s.k);
                Buf bias("f32", s.k);
                Buf dscal("f32", 1);
                Buf res(dt, size_t(s.n) * outP * outQ * kPitch);
                const Buf scale("f32", s.k);
                for(size_t i = 0; i < x.n; ++i)
                {
                    x.set(i, u(rng));
                }
                for(size_t i = 0; i < w.n; ++i)
                {
                    w.set(i, u(rng) * 0.5f);
                }
                for(size_t i = 0; i < bias.n; ++i)
                {
                    bias.set(i, 0.5f * u(rng));
                }
                for(size_t i = 0; i < res.n; ++i)
                {
                    res.set(i, u(rng));
                }
                dscal.set(0, 1.75f);
                for(Buf* b : {&x, &w, &bias, &dscal, &res})
                {
                    b->up();
                }
                HIP_OK(hipMemset(y.dev, 0x7f, y.host.size()));
                Operands o;
                o.bias = &bias;
                o.dscal = &dscal;
                o.res = &res;
                o.resIndex = [&](size_t n, size_t p, size_t q, size_t k) {
                    return ((n * outP + p) * outQ + q) * kPitch + k;
                };
                const std::string resIndex
                    = R"("index":["n","p","q","k"],"strides":["rs_n","rs_p","rs_q",1])";
                const std::string req = request(ch, dt, resIndex, isDw ? "i32" : "i64");
                ConvRun run;
                const std::vector<std::pair<const char*, void*>> ptrs = {{"x", x.dev},
                                                                         {"w", w.dev},
                                                                         {"y", y.dev},
                                                                         {"bias", bias.dev},
                                                                         {"dscal", dscal.dev},
                                                                         {"res", res.dev}};
                const std::vector<std::pair<const char*, double>> floats
                    = {{"lo", 0.1}, {"hi", 1.5}, {"slope", 0.05}, {"dv", 1.25}};
                bool built;
                if(isDw)
                {
                    built = run.build(
                        ctx,
                        dw,
                        [&](jitkcKnobs_t* kn) {
                            // The rowtile variant of the depthwise VALU engine, 4x8 tile, 2 channels a lane.
                            KNOB_OK(jitkcKnobsSetEnum(kn, "dtype", dt.c_str(), nullptr));
                            KNOB_OK(jitkcKnobsSetEnum(kn, "variant", "rowtile", nullptr));
                            KNOB_OK(jitkcKnobsSetEnum(kn, "tile", "t4x8", nullptr));
                            for(auto [n, v] : {std::pair{"k", 3}, {"stride", 1}, {"vec", 2}})
                            {
                                KNOB_OK(jitkcKnobsSetInt(kn, n, v, nullptr));
                            }
                        },
                        req.c_str(),
                        target,
                        ptrs,
                        {{"N", s.n},
                         {"C", s.c},
                         {"D", 1},
                         {"H", s.h},
                         {"W", s.w},
                         {"K", s.k},
                         {"G", s.g},
                         {"Z", 1},
                         {"P", outP},
                         {"Q", outQ},
                         {"T", 1},
                         {"R", s.r},
                         {"S", s.s},
                         {"pad_d", 0},
                         {"pad_h", s.ph},
                         {"pad_w", s.pw},
                         {"stride_d", 1},
                         {"stride_h", s.sh},
                         {"stride_w", s.sw},
                         {"dil_d", 1},
                         {"dil_h", s.dh},
                         {"dil_w", s.dw},
                         {"flip", 0},
                         // packed NHWC strides (the descriptor's layout check)
                         {"x_sn", s.h * s.w * s.c},
                         {"x_sc", 1},
                         {"x_sd", s.h * s.w * s.c},
                         {"x_sh", s.w * s.c},
                         {"x_sw", s.c},
                         {"w_sk", s.r * s.s},
                         {"w_sc", s.r * s.s},
                         {"w_sd", s.r * s.s},
                         {"w_sh", s.s},
                         {"w_sw", 1},
                         {"y_sn", outP * outQ * s.k},
                         {"y_sk", 1},
                         {"y_sz", outP * outQ * s.k},
                         {"y_sp", outQ * s.k},
                         {"y_sq", s.k},
                         {"rs_n", outP * outQ * kPitch},
                         {"rs_p", outQ * kPitch},
                         {"rs_q", kPitch}},
                        floats);
                }
                else
                {
                    built = run.build(
                        ctx,
                        igemm,
                        [&](jitkcKnobs_t* kn) { igemmKnobs(kn, dt, igemmAtom); },
                        req.c_str(),
                        target,
                        ptrs,
                        {{"N", s.n},
                         {"C", s.c},
                         {"D", 1},
                         {"H", s.h},
                         {"W", s.w},
                         {"K", s.k},
                         {"G", s.g},
                         {"Z", 1},
                         {"P", outP},
                         {"Q", outQ},
                         {"T", 1},
                         {"R", s.r},
                         {"S", s.s},
                         {"pad_d", 0},
                         {"pad_h", s.ph},
                         {"pad_w", s.pw},
                         {"stride_d", 1},
                         {"stride_h", s.sh},
                         {"stride_w", s.sw},
                         {"dil_d", 1},
                         {"dil_h", s.dh},
                         {"dil_w", s.dw},
                         {"xcds", 1},
                         {"rs_n", outP * outQ * kPitch},
                         {"rs_p", outQ * kPitch},
                         {"rs_q", kPitch}},
                        floats);
                }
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
                // Epilogue chains only: no prologue, so the prologue operand type is unused.
                std::vector<double> ref
                    = convRef(s, x, w, scale, bias, ConvFuse::NONE, isDw ? "f32" : dt);
                for(size_t i = 0; i < ref.size(); ++i)
                {
                    const size_t k = i % s.k;
                    const size_t pix = i / s.k;
                    const size_t q = pix % outQ;
                    const size_t p = (pix / outQ) % outP;
                    const size_t n = pix / (size_t(outP) * outQ);
                    ref[i] = ch.ref(double(float(ref[i])), n, p, q, k, o);
                }
                const double err = convMaxErr(y, ref);
                const bool ok
                    = convOk(err,
                             dt,
                             root
                                 + (isDw ? "/depthwise/kernels/conv_depthwise_valu_fwd/"
                                           "conv_depthwise_valu_fwd.jitkcd.json"
                                         : "/igemm/kernels/conv_igemm/conv_igemm_fwd.jitkcd.json"));
                failures += static_cast<int>(!ok);
                std::printf("%-5s %-4s %-44s compile %6.1f ms  err %.2e  %s\n",
                            isDw ? "dw" : "igemm",
                            dt.c_str(),
                            ch.name,
                            run.compileMs,
                            err,
                            ok ? "PASS" : "FAIL");
            }
        }
    }
    // Malformed requests are refused with a diagnostic, not compiled.
    const auto bad = std::to_array<const char*>({
        R"({"schema":"jitkc.fusion/v0","params":[{"name":"r","type":"ptr<f16,global>"}],"hooks":{"y":[{"op":"add","rhs":{"param":"r","index":["n","k"]}}]}})",
        R"({"schema":"jitkc.fusion/v0","hooks":{"y":[{"op":"relu","alpha":1.0}]}})",
        R"({"schema":"jitkc.fusion/v0","params":[{"name":"s","type":"ptr<f32,global>"}],"hooks":{"y":[{"op":"elu","alpha":{"param":"s"}}]}})",
        R"({"schema":"jitkc.fusion/v0","params":[{"name":"r","type":"ptr<f16,global>"}],"hooks":{"y":[{"op":"add","rhs":{"param":"r","index":["n","nope"],"strides":["K",1]}}]}})",
        R"({"schema":"jitkc.fusion/v0","params":[{"name":"r","type":"ptr<f16,global>"}],"hooks":{"y":[{"op":"add","rhs":{"param":"r","index":["n","k"],"strides":["NOPE",1]}}]}})",
    });
    for(const char* b : bad)
    {
        if(!igemmApplies)
        {
            break; // the requests name igemm's index space; a declined kernel would refuse them for the wrong reason
        }
        jitkcKnobs_t* kn;
        jitkcKnobsCreate(igemm, &kn);
        igemmKnobs(kn, "f16", igemmAtom);
        const jitkcCompileOptions_t opts{
            .structSize = sizeof(jitkcCompileOptions_t), .emit = 0, .fusionJson = b, .flags = 0};
        jitkcArtifact_t* art = nullptr;
        jitkcDiag_t* dg = nullptr;
        const bool refused = jitkcCompile(ctx, igemm, kn, target.c_str(), &opts, &art, &dg)
                             != JITKC_STATUS_SUCCESS;
        std::printf("bad request refused: %s (%s)\n",
                    refused ? "yes" : "NO",
                    refused ? jitkcDiagMessage(dg) : "");
        failures += static_cast<int>(!refused);
        ++runs;
        if(art != nullptr)
        {
            jitkcArtifactDestroy(art);
        }
        jitkcKnobsDestroy(kn);
    }
    std::printf("%d runs, %s\n", runs, (failures != 0) ? "FAILED" : "ALL PASS");
    return static_cast<int>(failures != 0);
}

} // namespace

int main(int argc, char** argv)
{
    try
    {
        return runTest(argc, argv);
    }
    catch(const std::exception& e)
    {
        std::fprintf(stderr, "error: %s\n", e.what());
    }
    catch(...)
    {
        std::fprintf(stderr, "error: unknown exception\n");
    }
    return 1;
}
