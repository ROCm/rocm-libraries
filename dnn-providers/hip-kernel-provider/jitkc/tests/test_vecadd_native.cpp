// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// jitkc-ctest: dir=none link=compiler
// M0 gate: a C++ generator builds vector_add against descriptor-declared params; the artifact is
// reloaded from (code object, metadata JSON) only, kernargs and grid come from the C API, and the
// kernel launches with hipModuleLaunchKernel. Also checks byte-identical recompiles and a
// deviceless compile for other targets.
#include "core/compiler.h"
#include "jitkc/jitkc.h"

#include <hip/hip_runtime_api.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#define HIP_CHECK(x)                                                            \
    do                                                                          \
    {                                                                           \
        const hipError_t e_ = (x);                                              \
        if(e_ != hipSuccess)                                                    \
        {                                                                       \
            std::fprintf(stderr, "%s failed: %s\n", #x, hipGetErrorString(e_)); \
            return 1;                                                           \
        }                                                                       \
    } while(0)

static const char* kDesc = R"JSON({
  "schema": "jitkc.descriptor/v0",
  "name": "vector_add",
  "params": [
    {"name": "a", "type": "ptr<f32,global>", "noalias": true, "readonly": true},
    {"name": "b", "type": "ptr<f32,global>", "noalias": true, "readonly": true},
    {"name": "c", "type": "ptr<f32,global>", "noalias": true, "writeonly": true},
    {"name": "n", "type": "i32", "facts": ["n >= 1"]}
  ],
  "knobs": [{"name": "block", "type": "int", "values": [64, 128, 256], "default": 256}],
  "constraints": ["block % target.wave_size == 0"],
  "launch": {"workgroup": ["block"], "grid": ["ceil_div(n, block)"]}
})JSON";

static std::string gen(jitkc::GenContext& g)
{
    using namespace jitkc::ir;
    Builder& b = g.b;
    const Type i32 = Type::scalarTy(Scalar::I32);
    Value* i = b.binary(
        OpKind::ADD,
        b.binary(OpKind::MUL, b.blockId(0), b.constInt(i32, b.kernel().workgroupSize[0])),
        b.threadId(0));
    b.beginIf(b.cmp(CmpPred::LT, i, g.params["n"]));
    const Type f32 = Type::scalarTy(Scalar::F32);
    Value* x = b.load(b.ptrAdd(g.params["a"], i), f32);
    Value* y = b.load(b.ptrAdd(g.params["b"], i), f32);
    b.store(b.ptrAdd(g.params["c"], i), b.binary(OpKind::ADD, x, y));
    b.endIf();
    return {};
}

static jitkc::Stage compileFor(const jitkc::desc::Descriptor& d,
                               const std::string& target,
                               jitkc::Artifact& a,
                               std::string& diag)
{
    jitkc::CompileRequest req;
    req.descriptor = &d;
    req.knobs = {{"block", jitkc::desc::Val(int64_t(128))}};
    req.target = target;
    req.generator = gen;
    req.emitBir = true;
    return jitkc::compileKernel(req, a, diag);
}

int main(int argc, char** argv)
{
    const std::string target = argc > 1 ? argv[1] : "gfx1151";
    jitkc::desc::Descriptor d;
    if(const auto e = jitkc::desc::parseDescriptor(kDesc, d); !e.empty())
    {
        std::fprintf(stderr, "descriptor: %s\n", e.c_str());
        return 1;
    }
    jitkc::Artifact a1;
    jitkc::Artifact a2;
    std::string diag;
    if(compileFor(d, target, a1, diag) != jitkc::Stage::OK)
    {
        std::fprintf(stderr, "compile failed: %s\n", diag.c_str());
        return 1;
    }
    std::printf("%s", a1.bir.c_str());
    std::printf("metadata:\n%s\n", a1.metadataJson.c_str());
    if(compileFor(d, target, a2, diag) != jitkc::Stage::OK || a1.codeObject != a2.codeObject
       || a1.key != a2.key)
    {
        std::fprintf(stderr, "FAIL: recompile is not byte-identical\n");
        return 1;
    }
    std::printf("recompile byte-identical: yes (%zu bytes, key %s)\n",
                a1.codeObject.size(),
                a1.key.c_str());

    // Deviceless compiles for other targets (T1/T2).
    for(const char* t : {"gfx950", "gfx942", "gfx11-generic"})
    {
        jitkc::Artifact o;
        const jitkc::Stage s = compileFor(d, t, o, diag);
        std::printf("deviceless compile %-14s: %s %s\n",
                    t,
                    s == jitkc::Stage::OK ? "ok" : "FAILED",
                    s == jitkc::Stage::OK ? (std::to_string(o.codeObject.size()) + " bytes").c_str()
                                          : diag.c_str());
        if(s != jitkc::Stage::OK)
        {
            return 1;
        }
    }

    // Reload from bytes + metadata only (T3), then launch via the C API helpers.
    jitkcArtifact_t* art = nullptr;
    jitkcDiag_t* dg = nullptr;
    if(jitkcArtifactLoad(
           a1.codeObject.data(), a1.codeObject.size(), a1.metadataJson.c_str(), &art, &dg)
       != JITKC_STATUS_SUCCESS)
    {
        std::fprintf(stderr, "artifact load: %s\n", jitkcDiagMessage(dg));
        return 1;
    }

    const int n = 1000003;
    std::vector<float> ha(n);
    std::vector<float> hb(n);
    std::vector<float> hc(n, -1.0f);
    for(int i = 0; i < n; ++i)
    {
        ha[i] = 0.5f * static_cast<float>(i);
        hb[i] = 1.0f - static_cast<float>(i);
    }
    float* da;
    float* db;
    float* dc;
    HIP_CHECK(hipMalloc(&da, n * sizeof(float)));
    HIP_CHECK(hipMalloc(&db, n * sizeof(float)));
    HIP_CHECK(hipMalloc(&dc, n * sizeof(float)));
    HIP_CHECK(hipMemcpy(da, ha.data(), n * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(db, hb.data(), n * sizeof(float), hipMemcpyHostToDevice));

    jitkcArgs_t* args;
    jitkcArgsCreate(&args);
    jitkcArgsSetPtr(args, "a", da);
    jitkcArgsSetPtr(args, "b", db);
    jitkcArgsSetPtr(args, "c", dc);
    jitkcArgsSetInt(args, "n", n);
    if(jitkcArtifactCheckArgs(art, args, &dg) != JITKC_STATUS_SUCCESS)
    {
        std::fprintf(stderr, "check_args: %s\n", jitkcDiagMessage(dg));
        return 1;
    }
    size_t ksize = 0;
    jitkcArtifactPackKernargs(art, args, nullptr, 0, &ksize, nullptr);
    std::vector<uint8_t> kargs(ksize);
    if(jitkcArtifactPackKernargs(art, args, kargs.data(), kargs.size(), &ksize, &dg)
       != JITKC_STATUS_SUCCESS)
    {
        std::fprintf(stderr, "pack: %s\n", jitkcDiagMessage(dg));
        return 1;
    }
    std::array<uint32_t, 3> grid{};
    std::array<uint32_t, 3> block{};
    uint32_t lds = 0;
    if(jitkcArtifactLaunchDims(art, args, grid.data(), block.data(), &lds, &dg)
       != JITKC_STATUS_SUCCESS)
    {
        std::fprintf(stderr, "launch dims: %s\n", jitkcDiagMessage(dg));
        return 1;
    }
    std::printf("launch: grid %u x %u x %u, block %u x %u x %u, kernarg %zu bytes\n",
                grid[0],
                grid[1],
                grid[2],
                block[0],
                block[1],
                block[2],
                ksize);

    const void* co;
    size_t cosz;
    jitkcArtifactCodeObject(art, &co, &cosz);
    hipModule_t mod;
    hipFunction_t fn;
    HIP_CHECK(hipModuleLoadData(&mod, co));
    HIP_CHECK(hipModuleGetFunction(&fn, mod, jitkcArtifactSymbol(art)));
    std::array<void*, 5> config = {HIP_LAUNCH_PARAM_BUFFER_POINTER,
                                   kargs.data(),
                                   HIP_LAUNCH_PARAM_BUFFER_SIZE,
                                   &ksize,
                                   HIP_LAUNCH_PARAM_END};
    HIP_CHECK(hipModuleLaunchKernel(fn,
                                    grid[0],
                                    grid[1],
                                    grid[2],
                                    block[0],
                                    block[1],
                                    block[2],
                                    lds,
                                    nullptr,
                                    nullptr,
                                    config.data()));
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(hc.data(), dc, n * sizeof(float), hipMemcpyDeviceToHost));
    int bad = 0;
    for(int i = 0; i < n; ++i)
    {
        if(hc[i] != ha[i] + hb[i] && ++bad < 5)
        {
            std::fprintf(stderr, "mismatch at %d: %f vs %f\n", i, hc[i], ha[i] + hb[i]);
        }
    }
    std::printf("vector_add on %s: %s (%d mismatches of %d)\n",
                target.c_str(),
                (bad != 0) ? "FAIL" : "PASS",
                bad,
                n);

    // Applicability / facts reject bad runtime values without launching.
    jitkcArgsSetInt(args, "n", 0);
    const jitkcStatus_t s = jitkcArtifactCheckArgs(art, args, &dg);
    std::printf("fact check n=0: %s (%s)\n",
                s == JITKC_STATUS_UNSUPPORTED ? "rejected as expected" : "NOT rejected",
                s != JITKC_STATUS_SUCCESS ? jitkcDiagMessage(dg) : "");
    hipFree(da);
    hipFree(db);
    hipFree(dc);
    hipModuleUnload(mod);
    jitkcArgsDestroy(args);
    jitkcArtifactDestroy(art);
    return static_cast<int>((static_cast<int>(bad != 0) != 0) || s != JITKC_STATUS_UNSUPPORTED);
}
