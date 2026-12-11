/* Copyright © Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * jitkc C API example: compile an example kernel at run time and launch it with HIP.
 *
 *   c_api_vecadd [descriptor.jitkcd.json] [target]
 *
 * The descriptor defaults to examples/vector_add/vector_add.jitkcd.json in the source tree; the target
 * defaults to the processor of HIP device 0 (for example gfx1151). The program:
 *
 *   1. creates a context and loads the kernel (descriptor + kernel file);
 *   2. sets knobs and checks them without compiling, and shows the diagnostic for a bad knob value;
 *   3. compiles (in a jitkc-worker process) and launches c = a + b with jitkcLaunch, then checks the result;
 *   4. compiles again with a fusion request (c = relu(alpha * (a + b)), alpha a by-value launch
 *      argument) and checks that result;
 *   5. saves the fused artifact's code object and metadata, loads them back, and compares keys;
 *   6. prepares the reloaded artifact on the device, captures a launch into a HIP graph and replays it;
 *   7. compiles the first variant again, which the in-process artifact cache answers.
 *
 * Every launch goes through jitkcLaunch on the program's own stream.
 *
 * Exit status 0 means every check passed.
 */
// NOLINTNEXTLINE(bugprone-reserved-identifier): HIP headers select the AMD platform from this macro
#define __HIP_PLATFORM_AMD__ 1
#include <hip/hip_runtime_api.h>

#include <jitkc/jitkc.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef JITKC_EXAMPLE_DESCRIPTOR
#define JITKC_EXAMPLE_DESCRIPTOR "examples/vector_add/vector_add.jitkcd.json"
#endif

#define HIP_CHECK(call)                                                                           \
    do                                                                                            \
    {                                                                                             \
        hipError_t e_ = (call);                                                                   \
        if(e_ != hipSuccess)                                                                      \
        {                                                                                         \
            fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #call, hipGetErrorString(e_)); \
            exit(1);                                                                              \
        }                                                                                         \
    } while(0)

/* Prints a failed call's status, failure class and diagnostic, then destroys the diagnostic. */
static int report(const char* what, jitkcStatus_t s, jitkcDiag_t* d)
{
    fprintf(stderr, "%s: %s", what, jitkcStatusString(s));
    if(d && jitkcDiagFailure(d) != JITKC_FAILURE_NONE)
    {
        fprintf(stderr,
                " [%s%s]",
                jitkcFailureString(jitkcDiagFailure(d)),
                jitkcDiagCached(d) ? ", cached" : "");
    }
    fprintf(stderr, "\n  %s\n", d ? jitkcDiagMessage(d) : "");
    jitkcDiagDestroy(d);
    return 1;
}

/* jitkc's own messages (worker starts and failures) go through this callback. */
static void logMessage(int level, const char* message, void* user)
{
    (void)user;
    static const char* s_names[] = {"error", "warning", "info"};
    int index = level;
    if(index < 0)
    {
        index = 0;
    }
    else if(index > 2)
    {
        index = 2;
    }
    fprintf(stderr, "[jitkc %s] %s\n", s_names[index], message);
}

/* Binds the problem's runtime values by descriptor param name. alpha is a fusion param; the
 * unfused kernel has no such param, so it is bound only when asked for. */
static jitkcArgs_t* makeArgs(void* a, void* b, void* c, int n, const float* alpha)
{
    jitkcArgs_t* args = NULL;
    jitkcArgsCreate(&args);
    jitkcArgsSetPtr(args, "a", a);
    jitkcArgsSetPtr(args, "b", b);
    jitkcArgsSetPtr(args, "c", c);
    jitkcArgsSetInt(args, "n", n);
    if(alpha)
    {
        jitkcArgsSetFloat(args, "alpha", *alpha);
    }
    return args;
}

/* Launches the artifact on `stream` and waits for it. jitkcLaunch checks the runtime values against the
 * descriptor's facts, packs the kernel arguments, evaluates the launch geometry, loads the code object (once
 * per device, in a process-wide module cache) and enqueues the kernel. It creates no stream and does not
 * synchronize: waiting is the caller's choice. */
static int launch(const jitkcArtifact_t* art, const jitkcArgs_t* args, hipStream_t stream)
{
    jitkcDiag_t* d = NULL;
    uint32_t grid[3];
    uint32_t block[3];
    uint32_t lds = 0;
    jitkcStatus_t s = jitkcArtifactLaunchDims(art, args, grid, block, &lds, &d);
    if(s != JITKC_STATUS_SUCCESS)
    {
        return report("launch dims", s, d);
    }
    printf(
        "  launch %s: grid %u x %u x %u workgroups, workgroup %u x %u x %u, %u bytes dynamic LDS\n",
        jitkcArtifactSymbol(art),
        grid[0],
        grid[1],
        grid[2],
        block[0],
        block[1],
        block[2],
        lds);
    s = jitkcLaunch(art, args, stream, &d);
    if(s != JITKC_STATUS_SUCCESS)
    {
        return report("launch", s, d);
    }
    HIP_CHECK(hipStreamSynchronize(stream));
    return 0;
}

static int verify(
    const char* what, const float* got, const float* a, const float* b, int n, const float* alpha)
{
    int bad = 0;
    for(int i = 0; i < n; ++i)
    {
        float want = a[i] + b[i];
        if(alpha)
        {
            want = *alpha * want;
            want = want > 0.0f ? want : 0.0f;
        }
        if(got[i] != want && bad++ < 5)
        {
            fprintf(stderr, "  %s: c[%d] = %g, expected %g\n", what, i, got[i], want);
        }
    }
    printf("  %s: %s (%d elements)\n", what, bad ? "MISMATCH" : "ok", n);
    return bad != 0;
}

int main(int argc, char** argv)
{
    const char* descriptor = argc > 1 ? argv[1] : JITKC_EXAMPLE_DESCRIPTOR;

    /* The target: the device's processor name without feature flags ("gfx1151:xnack-" -> "gfx1151"). */
    char target[sizeof(((hipDeviceProp_t*)0)->gcnArchName)];
    if(argc > 2)
    {
        snprintf(target, sizeof(target), "%s", argv[2]);
    }
    else
    {
        hipDeviceProp_t prop;
        HIP_CHECK(hipGetDeviceProperties(&prop, 0));
        snprintf(target, sizeof(target), "%s", prop.gcnArchName);
        target[strcspn(target, ":")] = '\0';
    }
    printf("jitkc %s (C API %d), target %s\n", jitkcBuildId(), jitkcApiVersion(), target);
    if(!jitkcTargetFactsJson(target))
    {
        fprintf(stderr, "jitkc does not support target %s\n", target);
        return 1;
    }

    jitkcSetLogCallback(logMessage, NULL);

    /* 1. Context and kernel. Zero fields take defaults; the worker is found beside libjitkc. */
    jitkcContextOptions_t options;
    memset(&options, 0, sizeof(options));
    options.structSize = sizeof(options);
    options.workerPoolSize = 1;
    jitkcContext_t* ctx = NULL;
    jitkcDiag_t* d = NULL;
    jitkcStatus_t s = jitkcContextCreate(&options, &ctx);
    if(s != JITKC_STATUS_SUCCESS)
    {
        return report("context", s, NULL);
    }
    jitkcKernel_t* kernel = NULL;
    s = jitkcKernelLoadFile(ctx, descriptor, &kernel, &d);
    if(s != JITKC_STATUS_SUCCESS)
    {
        return report("load", s, d);
    }
    printf("loaded kernel '%s'\n", jitkcKernelName(kernel));

    /* 2. Knobs: start from the descriptor's defaults, set some, check without compiling. */
    jitkcKnobs_t* knobs = NULL;
    jitkcKnobsCreate(kernel, &knobs);
    s = jitkcKnobsSetJson(knobs, "{\"dtype\": \"f32\", \"block\": 256}", &d);
    if(s != JITKC_STATUS_SUCCESS)
    {
        return report("knobs", s, d);
    }
    s = jitkcCheck(kernel, knobs, target, &d);
    if(s != JITKC_STATUS_SUCCESS)
    {
        return report("check", s, d);
    }

    jitkcKnobs_t* bad = NULL;
    jitkcKnobsCreate(kernel, &bad);
    s = jitkcKnobsSetInt(bad, "block", 100, &d);
    printf("a block of 100 is refused before any compile: %s\n  %s\n",
           jitkcStatusString(s),
           d ? jitkcDiagMessage(d) : "");
    jitkcDiagDestroy(d);
    d = NULL;
    jitkcKnobsDestroy(bad);

    /* Device buffers. */
    enum
    {
        N = 100000
    };
    float* ha = malloc(N * sizeof(float));
    float* hb = malloc(N * sizeof(float));
    float* hc = malloc(N * sizeof(float));
    for(int i = 0; i < N; ++i)
    {
        ha[i] = (float)(i % 97) - 48.0f;
        hb[i] = 0.25f * (float)(i % 13);
    }
    void* da;
    void* db;
    void* dc;
    HIP_CHECK(hipMalloc(&da, N * sizeof(float)));
    HIP_CHECK(hipMalloc(&db, N * sizeof(float)));
    HIP_CHECK(hipMalloc(&dc, N * sizeof(float)));
    HIP_CHECK(hipMemcpy(da, ha, N * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(db, hb, N * sizeof(float), hipMemcpyHostToDevice));
    hipStream_t stream;
    HIP_CHECK(hipStreamCreate(&stream));
    int failed = 0;

    /* 3. Compile and launch the unfused kernel. */
    jitkcCompileOptions_t copts;
    memset(&copts, 0, sizeof(copts));
    copts.structSize = sizeof(copts);
    jitkcArtifact_t* plain = NULL;
    s = jitkcCompile(ctx, kernel, knobs, target, &copts, &plain, &d);
    if(s != JITKC_STATUS_SUCCESS)
    {
        return report("compile", s, d);
    }
    const void* co = NULL;
    size_t coSize = 0;
    jitkcArtifactCodeObject(plain, &co, &coSize);
    printf("compiled %s: %zu-byte code object, key %s\n",
           jitkcArtifactSymbol(plain),
           coSize,
           jitkcArtifactKey(plain));

    uint32_t offsets[8];
    size_t count = 0;
    jitkcArtifactArgOffsets(plain, offsets, 8, &count);
    printf("  kernarg offsets (a, b, c, n):");
    for(size_t i = 0; i < count && i < 8; ++i)
    {
        printf(" %u", offsets[i]);
    }
    printf("\n");

    jitkcArgs_t* args = makeArgs(da, db, dc, N, NULL);
    HIP_CHECK(hipMemset(dc, 0xff, N * sizeof(float)));
    failed |= launch(plain, args, stream);
    HIP_CHECK(hipMemcpy(hc, dc, N * sizeof(float), hipMemcpyDeviceToHost));
    failed |= verify("c = a + b", hc, ha, hb, N, NULL);
    jitkcArgsDestroy(args);

    /* 4. The same kernel with a fusion request on its epilogue hook "c". alpha is a new by-value
     *    param: it follows the descriptor's params in the kernarg layout and is bound by name. */
    const char* fusion = "{\"schema\": \"jitkc.fusion/v0\","
                         " \"params\": [{\"name\": \"alpha\", \"type\": \"f32\"}],"
                         " \"hooks\": {\"c\": [{\"op\": \"mul\", \"rhs\": {\"param\": \"alpha\"}}, "
                         "{\"op\": \"relu\"}]}}";
    copts.fusionJson = fusion;
    jitkcArtifact_t* fused = NULL;
    s = jitkcCompile(ctx, kernel, knobs, target, &copts, &fused, &d);
    if(s != JITKC_STATUS_SUCCESS)
    {
        return report("compile (fused)", s, d);
    }
    printf("compiled fused variant, key %s\n", jitkcArtifactKey(fused));
    const float alpha = -0.5f;
    args = makeArgs(da, db, dc, N, &alpha);
    HIP_CHECK(hipMemset(dc, 0xff, N * sizeof(float)));
    failed |= launch(fused, args, stream);
    HIP_CHECK(hipMemcpy(hc, dc, N * sizeof(float), hipMemcpyDeviceToHost));
    failed |= verify("c = relu(alpha * (a + b))", hc, ha, hb, N, &alpha);
    jitkcArgsDestroy(args);

    /* 5. Persist and reload: a consumer's own cache stores these two blobs under the key. */
    jitkcArtifactCodeObject(fused, &co, &coSize);
    void* savedCo = malloc(coSize);
    memcpy(savedCo, co, coSize);
    const char* meta = jitkcArtifactMetadataJson(fused);
    size_t metaSize = strlen(meta) + 1;
    char* savedMeta
        = malloc(metaSize); /* not strdup: ISO C11 has none, and MSVC deprecates the POSIX name */
    memcpy(savedMeta, meta, metaSize);
    jitkcArtifact_t* reloaded = NULL;
    s = jitkcArtifactLoad(savedCo, coSize, savedMeta, &reloaded, &d);
    if(s != JITKC_STATUS_SUCCESS)
    {
        return report("artifact load", s, d);
    }
    int sameKey = strcmp(jitkcArtifactKey(reloaded), jitkcArtifactKey(fused)) == 0;
    printf("reloaded artifact: key %s\n", sameKey ? "matches" : "DIFFERS");
    failed |= !sameKey;

    /* 6. HIP graphs: a module load is not allowed during stream capture, so the artifact is prepared on the
     *    device first; the captured launch then only enqueues the kernel (its arguments are recorded by value). */
    int device = 0;
    HIP_CHECK(hipGetDevice(&device));
    s = jitkcArtifactPrepare(reloaded, device, &d);
    if(s != JITKC_STATUS_SUCCESS)
    {
        return report("prepare", s, d);
    }
    args = makeArgs(da, db, dc, N, &alpha);
    HIP_CHECK(hipMemset(dc, 0xff, N * sizeof(float)));
    hipGraph_t graph;
    hipGraphExec_t exec;
    HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    s = jitkcLaunch(reloaded, args, stream, &d);
    HIP_CHECK(hipStreamEndCapture(stream, &graph));
    jitkcArgsDestroy(args);
    if(s != JITKC_STATUS_SUCCESS)
    {
        return report("launch (graph capture)", s, d);
    }
    HIP_CHECK(hipGraphInstantiate(&exec, graph, NULL, NULL, 0));
    HIP_CHECK(hipGraphLaunch(exec, stream));
    HIP_CHECK(hipStreamSynchronize(stream));
    HIP_CHECK(hipMemcpy(hc, dc, N * sizeof(float), hipMemcpyDeviceToHost));
    failed |= verify("graph replay of the reloaded artifact", hc, ha, hb, N, &alpha);
    HIP_CHECK(hipGraphExecDestroy(exec));
    HIP_CHECK(hipGraphDestroy(graph));
    jitkcArtifactDestroy(reloaded);
    free(savedCo);
    free(savedMeta);

    /* 7. The same inputs again: answered by the in-process artifact cache, with the same key. */
    copts.fusionJson = NULL;
    jitkcArtifact_t* again = NULL;
    s = jitkcCompile(ctx, kernel, knobs, target, &copts, &again, &d);
    if(s != JITKC_STATUS_SUCCESS)
    {
        return report("compile (again)", s, d);
    }
    sameKey = strcmp(jitkcArtifactKey(again), jitkcArtifactKey(plain)) == 0;
    printf("compiled again: key %s\n", sameKey ? "matches" : "DIFFERS");
    failed |= !sameKey;
    printf("worker pool: %s\n", jitkcContextWorkerStatsJson(ctx));

    jitkcArtifactDestroy(again);
    jitkcArtifactDestroy(fused);
    jitkcArtifactDestroy(plain);
    jitkcKnobsDestroy(knobs);
    jitkcKernelDestroy(kernel);
    jitkcContextDestroy(ctx);
    HIP_CHECK(hipStreamDestroy(stream));
    HIP_CHECK(hipFree(da));
    HIP_CHECK(hipFree(db));
    HIP_CHECK(hipFree(dc));
    free(ha);
    free(hb);
    free(hc);
    printf("%s\n", failed ? "FAILED" : "PASSED");
    return failed;
}
