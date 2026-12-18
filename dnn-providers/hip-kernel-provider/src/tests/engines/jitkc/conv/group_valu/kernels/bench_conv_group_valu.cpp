// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// jitkc_bench_conv_group_valu: ablation of the GROUP_VALU kernels' planner-derived (baked) knobs. For each shape
// class it times the main kernel as the planner compiles it (wide loads/stores, no ragged masks, no upsampling
// checks where the problem has none) against the generic form a runtime-only kernel would need on every problem
// (element loads, ragged and column masks on, backward data's per-row upsampling checks on), and the two knobs one
// at a time. Same problem, same buffers; the prepared filter is written once by the prepare stage.
//
//   jitkc_bench_conv_group_valu <src/engines/jitkc/conv dir> <target>
//
// Timing: 3 warm-up launches, then 5 rounds of 20 launches between hipEvents per variant, the variants of a case
// interleaved round by round; the median round's mean per launch. Shape classes only (no model names).
#include "conv_ref.h"

#include <algorithm>
#include <array>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace jitkc_test;

namespace
{

struct Shape
{
    const char* cls;
    const char* dir; ///< "fwd", "bwd" or "wrw"
    int n, c, k, g;
    int d, h, w, t, r, s; ///< input extents; filter
    int pad, stride; ///< every spatial axis
    bool nhwc;
    int kb, cb, p, nw; ///< the tile (shipped on gfx942)
};

int outDim(int i, int f, int pad, int stride)
{
    return (i + 2 * pad - f) / stride + 1;
}

double medianOf(std::vector<double> v)
{
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

/// Packed strides (n, c, d, h, w) of a [n, c, d, h, w] tensor.
std::array<int, 5> packedStrides(int n, int c, int d, int h, int w, bool nhwc)
{
    (void)n;
    if(nhwc)
    {
        return {d * h * w * c, 1, h * w * c, w * c, c};
    }
    return {c * d * h * w, d * h * w, h * w, w, 1};
}

struct Variant
{
    std::string name;
    std::string knobs; ///< JSON knob vector
};

int runShape(jitkcContext_t* ctx,
             const std::string& root,
             const std::string& target,
             const Shape& sh,
             int wave,
             int units)
{
    const bool wrw = std::string(sh.dir) == "wrw";
    const bool bwd = std::string(sh.dir) == "bwd";
    const std::string desc
        = root
          + (wrw ? "/group_valu/kernels/conv_group_valu_wrw/conv_group_valu_wrw.jitkcd.json"
                 : std::string("/group_valu/kernels/conv_group_valu/conv_group_valu_") + sh.dir
                       + ".jitkcd.json");
    jitkcKernel_t* kern = nullptr;
    jitkcDiag_t* d = nullptr;
    if(jitkcKernelLoadFile(ctx, desc.c_str(), &kern, &d) != JITKC_STATUS_SUCCESS)
    {
        std::fprintf(stderr, "load %s: %s\n", desc.c_str(), jitkcDiagMessage(d));
        return 1;
    }
    const int z = outDim(sh.d, sh.t, sh.t > 1 ? sh.pad : 0, sh.t > 1 ? sh.stride : 1);
    const int pp = outDim(sh.h, sh.r, sh.pad, sh.stride);
    const int q = outDim(sh.w, sh.s, sh.pad, sh.stride);
    const auto xs = packedStrides(sh.n, sh.c, sh.d, sh.h, sh.w, sh.nhwc);
    const auto ys = packedStrides(sh.n, sh.k, z, pp, q, sh.nhwc);
    const auto ws = packedStrides(sh.k, sh.c / sh.g, sh.t, sh.r, sh.s, false);
    const std::string dt = "f32";
    Buf x(dt, size_t(sh.n) * xs[0]);
    Buf y(dt, size_t(sh.n) * ys[0]);
    Buf w(dt, size_t(sh.k) * ws[0]);
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    for(Buf* b : {&x, &y, &w})
    {
        for(size_t i = 0; i < b->n; ++i)
        {
            b->set(i, u(rng));
        }
        b->up();
    }
    const int cpg = sh.c / sh.g;
    const int kpg = sh.k / sh.g;
    const int ci = bwd ? kpg : cpg;
    const int ko = bwd ? cpg : kpg;
    // Lanes a row and rows a pass, as the planner.
    const int kinW = bwd ? q : sh.w;
    const int koutW = bwd ? sh.w : q;
    const int own = wrw ? sh.p * sh.stride : (bwd ? sh.p / sh.stride : sh.p * sh.stride);
    int lanes = 1;
    while(lanes < std::max((kinW + own - 1) / own, ((wrw ? q : koutW) + sh.p - 1) / sh.p))
    {
        lanes *= 2;
    }
    const int rpw = wave / lanes;
    const int rows = wrw ? sh.n * z * pp : sh.n * (bwd ? sh.d * sh.h : z * pp);
    const int blocksY = sh.g * (ko / sh.kb);
    const int rowBlocks = std::clamp((4 * units + blocksY - 1) / blocksY,
                                     1,
                                     std::max(1, (rows + sh.nw * rpw - 1) / (sh.nw * rpw)));
    const int rowsPerBlock = ((rows + rowBlocks - 1) / rowBlocks + rpw - 1) / rpw * rpw;
    const bool nchw = !sh.nhwc;
    const bool ragged = nchw && (kinW % own != 0 || koutW % sh.p != 0);
    const bool colmask = (wrw ? q : koutW) % sh.p != 0;
    if(ragged || colmask)
    {
        std::printf("%-44s skipped (ragged shape: the generic form is the planner's)\n", sh.cls);
        jitkcKernelDestroy(kern);
        return 0;
    }
    const auto wide = [](int runBytes) {
        for(int vb : {16, 8})
        {
            if(runBytes % vb == 0)
            {
                return vb;
            }
        }
        return 0;
    };
    const int vbx = nchw ? wide(own * 4) : wide((wrw ? sh.cb : sh.cb) * 4);
    const int vby = nchw ? wide(sh.p * 4) : wide((wrw ? sh.kb : sh.kb) * 4);
    char base[512];
    if(wrw)
    {
        std::snprintf(
            base,
            sizeof(base),
            R"("dtype":"f32","layout":"%s","fr":%d,"fs":%d,"sw":%d,"pw":%d,"cb":%d,"kb":%d,"p":%d,"nw":%d,"d3":%s)",
            nchw ? "nchw" : "nhwc",
            sh.r,
            sh.s,
            sh.stride,
            sh.pad,
            sh.cb,
            sh.kb,
            sh.p,
            sh.nw,
            sh.t > 1 ? "true" : "false");
    }
    else
    {
        std::snprintf(
            base,
            sizeof(base),
            R"("dtype":"f32","layout":"%s","fd":%d,"sw":%d,"kb":%d,"cb":%d,"p":%d,"nw":%d)",
            nchw ? "nchw" : "nhwc",
            sh.t,
            sh.stride,
            sh.kb,
            sh.cb,
            sh.p,
            sh.nw);
    }
    const auto knobs = [&](int vx, int vy, bool rg, bool cm) {
        return std::string("{") + base + ",\"vbx\":" + std::to_string(vx)
               + ",\"vby\":" + std::to_string(vy) + ",\"ragged\":" + (rg ? "true" : "false")
               + ",\"colmask\":" + (cm ? "true" : "false") + "}";
    };
    std::vector<Variant> variants{{"planner", knobs(vbx, vby, false, false)}};
    if(nchw)
    {
        variants.push_back({"ragged+colmask on (element loads)", knobs(0, 0, true, true)});
    }
    variants.push_back({"generic (all on)", knobs(0, 0, nchw, nchw)});

    std::vector<std::pair<const char*, int>> ints{{"N", sh.n},
                                                  {"C", sh.c},
                                                  {"K", sh.k},
                                                  {"G", sh.g},
                                                  {"D", sh.d},
                                                  {"H", sh.h},
                                                  {"W", sh.w},
                                                  {"Z", z},
                                                  {"P", pp},
                                                  {"Q", q},
                                                  {"T", sh.t},
                                                  {"R", sh.r},
                                                  {"S", sh.s},
                                                  {"pad_d", sh.t > 1 ? sh.pad : 0},
                                                  {"pad_h", sh.pad},
                                                  {"pad_w", sh.pad},
                                                  {"stride_d", sh.t > 1 ? sh.stride : 1},
                                                  {"stride_h", sh.stride},
                                                  {"stride_w", sh.stride},
                                                  {"dil_d", 1},
                                                  {"dil_h", 1},
                                                  {"dil_w", 1},
                                                  {"x_sn", xs[0]},
                                                  {"x_sc", xs[1]},
                                                  {"x_sd", xs[2]},
                                                  {"x_sh", xs[3]},
                                                  {"x_sw", xs[4]},
                                                  {"w_sk", ws[0]},
                                                  {"w_sc", ws[1]},
                                                  {"w_sd", ws[2]},
                                                  {"w_sh", ws[3]},
                                                  {"w_sw", ws[4]},
                                                  {"y_sn", ys[0]},
                                                  {"y_sk", ys[1]},
                                                  {"y_sz", ys[2]},
                                                  {"y_sp", ys[3]},
                                                  {"y_sq", ys[4]},
                                                  {"flip", 0}};
    if(wrw)
    {
        ints.push_back({"rows_per_split", rows});
        ints.push_back({"chunk", 1});
        ints.push_back({"items_per_image", 1});
        ints.push_back({"items_per_split", 1});
    }
    else
    {
        ints.push_back({"rows_per_block", rowsPerBlock});
    }
    void* wt = nullptr;
    const size_t wtBytes = size_t(sh.g) * ko * ci * sh.t * sh.r * sh.s * 4;
    HIP_OK(hipMalloc(&wt, std::max<size_t>(wtBytes, 256)));
    std::vector<std::pair<const char*, void*>> ptrs{{"x", x.dev}, {"w", w.dev}, {"y", y.dev}};
    if(wrw)
    {
        ptrs.push_back({"part", w.dev});
    }
    else
    {
        ptrs.push_back({"wt", wt});
        ptrs.push_back({"wt_out", wt});
        ConvRun prep;
        const std::string pk = std::string("{") + base + ",\"stage\":\"prepare\"}";
        if(!prep.build(
               ctx,
               kern,
               [&](jitkcKnobs_t* kn) { jitkcKnobsSetJson(kn, pk.c_str(), nullptr); },
               nullptr,
               target,
               ptrs,
               ints))
        {
            std::printf("%-44s FAIL (prepare compile)\n", sh.cls);
            return 1;
        }
        prep.launch();
        HIP_OK(hipDeviceSynchronize());
    }
    std::vector<std::unique_ptr<ConvRun>> runs;
    for(const auto& v : variants)
    {
        auto r = std::make_unique<ConvRun>();
        if(!r->build(
               ctx,
               kern,
               [&](jitkcKnobs_t* kn) { jitkcKnobsSetJson(kn, v.knobs.c_str(), nullptr); },
               nullptr,
               target,
               ptrs,
               ints))
        {
            std::printf("%-44s %s: FAIL (compile)\n", sh.cls, v.name.c_str());
            return 1;
        }
        runs.push_back(std::move(r));
    }
    hipEvent_t a;
    hipEvent_t b;
    HIP_OK(hipEventCreate(&a));
    HIP_OK(hipEventCreate(&b));
    std::vector<std::vector<double>> us(runs.size());
    for(auto& r : runs)
    {
        for(int i = 0; i < 3; ++i)
        {
            r->launch();
        }
    }
    for(int round = 0; round < 5; ++round)
    {
        for(size_t vi = 0; vi < runs.size(); ++vi)
        {
            HIP_OK(hipEventRecord(a));
            for(int i = 0; i < 20; ++i)
            {
                runs[vi]->launch();
            }
            HIP_OK(hipEventRecord(b));
            HIP_OK(hipEventSynchronize(b));
            float ms = 0;
            HIP_OK(hipEventElapsedTime(&ms, a, b));
            us[vi].push_back(double(ms) * 1000.0 / 20);
        }
    }
    (void)hipEventDestroy(a);
    (void)hipEventDestroy(b);
    const double ref = medianOf(us[0]);
    for(size_t vi = 0; vi < runs.size(); ++vi)
    {
        const double t = medianOf(us[vi]);
        std::printf("%-44s %-36s %9.1f us  %5.2fx of planner time\n",
                    sh.cls,
                    variants[vi].name.c_str(),
                    t,
                    t / ref);
    }
    (void)hipFree(wt);
    jitkcKernelDestroy(kern);
    return 0;
}

} // namespace

int main(int argc, char** argv)
{
    const std::string root = argc > 1 ? argv[1] : "src/engines/jitkc/conv";
    const std::string target = argc > 2 ? argv[2] : "gfx942";
    int device = 0;
    HIP_OK(hipGetDevice(&device));
    hipDeviceProp_t prop{};
    HIP_OK(hipGetDeviceProperties(&prop, device));
    jitkcContext_t* ctx = nullptr;
    jitkcContextCreate(nullptr, &ctx);
    // Shape classes (real-model layer classes, no model names); tiles shipped on the matrix-core arches.
    const std::vector<Shape> shapes{
        {"fwd grouped 4ch/group 3x3 56x56 nchw",
         "fwd",
         8,
         128,
         128,
         32,
         1,
         56,
         56,
         1,
         3,
         3,
         1,
         1,
         false,
         4,
         2,
         8,
         2},
        {"fwd grouped 8ch/group 3x3 28x28 nchw",
         "fwd",
         8,
         256,
         256,
         32,
         1,
         28,
         28,
         1,
         3,
         3,
         1,
         1,
         false,
         8,
         2,
         4,
         2},
        {"fwd grouped 4ch/group 3x3 s2 56x56 nchw",
         "fwd",
         8,
         128,
         128,
         32,
         1,
         56,
         56,
         1,
         3,
         3,
         1,
         2,
         false,
         4,
         2,
         4,
         2},
        {"fwd grouped 4ch/group 3x3x3 8x28x28 ncdhw",
         "fwd",
         4,
         64,
         64,
         16,
         8,
         28,
         28,
         3,
         3,
         3,
         1,
         1,
         false,
         4,
         2,
         4,
         2},
        {"fwd grouped 4ch/group 3x3 56x56 nhwc",
         "fwd",
         8,
         128,
         128,
         32,
         1,
         56,
         56,
         1,
         3,
         3,
         1,
         1,
         true,
         4,
         2,
         8,
         2},
        {"bwd grouped 4ch/group 3x3 56x56 nchw",
         "bwd",
         8,
         128,
         128,
         32,
         1,
         56,
         56,
         1,
         3,
         3,
         1,
         1,
         false,
         4,
         2,
         8,
         2},
        {"bwd grouped 4ch/group 3x3 s2 56x56 nchw",
         "bwd",
         8,
         128,
         128,
         32,
         1,
         56,
         56,
         1,
         3,
         3,
         1,
         2,
         false,
         4,
         2,
         4,
         2},
        {"bwd grouped 4ch/group 3x3x3 8x28x28 ncdhw",
         "bwd",
         4,
         64,
         64,
         16,
         8,
         28,
         28,
         3,
         3,
         3,
         1,
         1,
         false,
         4,
         2,
         4,
         2},
        {"wrw grouped 4ch/group 3x3 56x56 nchw",
         "wrw",
         8,
         128,
         128,
         32,
         1,
         56,
         56,
         1,
         3,
         3,
         1,
         1,
         false,
         4,
         1,
         8,
         2},
        {"wrw depthwise 3x3 56x56 nchw",
         "wrw",
         8,
         96,
         96,
         96,
         1,
         56,
         56,
         1,
         3,
         3,
         1,
         1,
         false,
         1,
         1,
         4,
         2},
    };
    int failures = 0;
    for(const Shape& sh : shapes)
    {
        failures += runShape(ctx, root, target, sh, prop.warpSize, prop.multiProcessorCount);
    }
    jitkcContextDestroy(ctx);
    return failures != 0 ? 1 : 0;
}
