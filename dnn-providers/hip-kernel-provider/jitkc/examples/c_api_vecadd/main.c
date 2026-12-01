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
 *   3. compiles (in a jitkc-worker process) and launches c = a + b with jitkc_launch, then checks the result;
 *   4. compiles again with a fusion request (c = relu(alpha * (a + b)), alpha a by-value launch
 *      argument) and checks that result;
 *   5. saves the fused artifact's code object and metadata, loads them back, and compares keys;
 *   6. prepares the reloaded artifact on the device, captures a launch into a HIP graph and replays it;
 *   7. compiles the first variant again, which the in-process artifact cache answers.
 *
 * Every launch goes through jitkc_launch on the program's own stream.
 *
 * Exit status 0 means every check passed.
 */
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
static int report(const char* what, jitkc_status s, jitkc_diag* d)
{
    fprintf(stderr, "%s: %s", what, jitkc_status_string(s));
    if(d && jitkc_diag_failure(d) != JITKC_FAILURE_NONE)
        fprintf(stderr,
                " [%s%s]",
                jitkc_failure_string(jitkc_diag_failure(d)),
                jitkc_diag_cached(d) ? ", cached" : "");
    fprintf(stderr, "\n  %s\n", d ? jitkc_diag_message(d) : "");
    jitkc_diag_destroy(d);
    return 1;
}

/* jitkc's own messages (worker starts and failures) go through this callback. */
static void log_message(int level, const char* message, void* user)
{
    (void)user;
    static const char* names[] = {"error", "warning", "info"};
    fprintf(stderr, "[jitkc %s] %s\n", names[level < 0 ? 0 : level > 2 ? 2 : level], message);
}

/* Binds the problem's runtime values by descriptor param name. alpha is a fusion param; the
 * unfused kernel has no such param, so it is bound only when asked for. */
static jitkc_args* make_args(void* a, void* b, void* c, int n, const float* alpha)
{
    jitkc_args* args = NULL;
    jitkc_args_create(&args);
    jitkc_args_set_ptr(args, "a", a);
    jitkc_args_set_ptr(args, "b", b);
    jitkc_args_set_ptr(args, "c", c);
    jitkc_args_set_int(args, "n", n);
    if(alpha)
        jitkc_args_set_float(args, "alpha", *alpha);
    return args;
}

/* Launches the artifact on `stream` and waits for it. jitkc_launch checks the runtime values against the
 * descriptor's facts, packs the kernel arguments, evaluates the launch geometry, loads the code object (once
 * per device, in a process-wide module cache) and enqueues the kernel. It creates no stream and does not
 * synchronize: waiting is the caller's choice. */
static int launch(const jitkc_artifact* art, const jitkc_args* args, hipStream_t stream)
{
    jitkc_diag* d = NULL;
    uint32_t grid[3], block[3], lds = 0;
    jitkc_status s = jitkc_artifact_launch_dims(art, args, grid, block, &lds, &d);
    if(s != JITKC_OK)
        return report("launch dims", s, d);
    printf(
        "  launch %s: grid %u x %u x %u workgroups, workgroup %u x %u x %u, %u bytes dynamic LDS\n",
        jitkc_artifact_symbol(art),
        grid[0],
        grid[1],
        grid[2],
        block[0],
        block[1],
        block[2],
        lds);
    if((s = jitkc_launch(art, args, stream, &d)) != JITKC_OK)
        return report("launch", s, d);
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
            fprintf(stderr, "  %s: c[%d] = %g, expected %g\n", what, i, got[i], want);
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
        snprintf(target, sizeof(target), "%s", argv[2]);
    else
    {
        hipDeviceProp_t prop;
        HIP_CHECK(hipGetDeviceProperties(&prop, 0));
        snprintf(target, sizeof(target), "%s", prop.gcnArchName);
        target[strcspn(target, ":")] = '\0';
    }
    printf("jitkc %s (C API %d), target %s\n", jitkc_build_id(), jitkc_api_version(), target);
    if(!jitkc_target_facts_json(target))
    {
        fprintf(stderr, "jitkc does not support target %s\n", target);
        return 1;
    }

    jitkc_set_log_callback(log_message, NULL);

    /* 1. Context and kernel. Zero fields take defaults; the worker is found beside libjitkc. */
    jitkc_context_options options;
    memset(&options, 0, sizeof(options));
    options.struct_size = sizeof(options);
    options.worker_pool_size = 1;
    jitkc_context* ctx = NULL;
    jitkc_diag* d = NULL;
    jitkc_status s = jitkc_context_create(&options, &ctx);
    if(s != JITKC_OK)
        return report("context", s, NULL);
    jitkc_kernel* kernel = NULL;
    if((s = jitkc_kernel_load_file(ctx, descriptor, &kernel, &d)) != JITKC_OK)
        return report("load", s, d);
    printf("loaded kernel '%s'\n", jitkc_kernel_name(kernel));

    /* 2. Knobs: start from the descriptor's defaults, set some, check without compiling. */
    jitkc_knobs* knobs = NULL;
    jitkc_knobs_create(kernel, &knobs);
    if((s = jitkc_knobs_set_json(knobs, "{\"dtype\": \"f32\", \"block\": 256}", &d)) != JITKC_OK)
        return report("knobs", s, d);
    if((s = jitkc_check(kernel, knobs, target, &d)) != JITKC_OK)
        return report("check", s, d);

    jitkc_knobs* bad = NULL;
    jitkc_knobs_create(kernel, &bad);
    s = jitkc_knobs_set_int(bad, "block", 100, &d);
    printf("a block of 100 is refused before any compile: %s\n  %s\n",
           jitkc_status_string(s),
           d ? jitkc_diag_message(d) : "");
    jitkc_diag_destroy(d);
    d = NULL;
    jitkc_knobs_destroy(bad);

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
    void *da, *db, *dc;
    HIP_CHECK(hipMalloc(&da, N * sizeof(float)));
    HIP_CHECK(hipMalloc(&db, N * sizeof(float)));
    HIP_CHECK(hipMalloc(&dc, N * sizeof(float)));
    HIP_CHECK(hipMemcpy(da, ha, N * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(db, hb, N * sizeof(float), hipMemcpyHostToDevice));
    hipStream_t stream;
    HIP_CHECK(hipStreamCreate(&stream));
    int failed = 0;

    /* 3. Compile and launch the unfused kernel. */
    jitkc_compile_options copts;
    memset(&copts, 0, sizeof(copts));
    copts.struct_size = sizeof(copts);
    jitkc_artifact* plain = NULL;
    if((s = jitkc_compile(ctx, kernel, knobs, target, &copts, &plain, &d)) != JITKC_OK)
        return report("compile", s, d);
    const void* co = NULL;
    size_t co_size = 0;
    jitkc_artifact_code_object(plain, &co, &co_size);
    printf("compiled %s: %zu-byte code object, key %s\n",
           jitkc_artifact_symbol(plain),
           co_size,
           jitkc_artifact_key(plain));

    uint32_t offsets[8];
    size_t count = 0;
    jitkc_artifact_arg_offsets(plain, offsets, 8, &count);
    printf("  kernarg offsets (a, b, c, n):");
    for(size_t i = 0; i < count && i < 8; ++i)
        printf(" %u", offsets[i]);
    printf("\n");

    jitkc_args* args = make_args(da, db, dc, N, NULL);
    HIP_CHECK(hipMemset(dc, 0xff, N * sizeof(float)));
    failed |= launch(plain, args, stream);
    HIP_CHECK(hipMemcpy(hc, dc, N * sizeof(float), hipMemcpyDeviceToHost));
    failed |= verify("c = a + b", hc, ha, hb, N, NULL);
    jitkc_args_destroy(args);

    /* 4. The same kernel with a fusion request on its epilogue hook "c". alpha is a new by-value
     *    param: it follows the descriptor's params in the kernarg layout and is bound by name. */
    const char* fusion = "{\"schema\": \"jitkc.fusion/v0\","
                         " \"params\": [{\"name\": \"alpha\", \"type\": \"f32\"}],"
                         " \"hooks\": {\"c\": [{\"op\": \"mul\", \"rhs\": {\"param\": \"alpha\"}}, "
                         "{\"op\": \"relu\"}]}}";
    copts.fusion_json = fusion;
    jitkc_artifact* fused = NULL;
    if((s = jitkc_compile(ctx, kernel, knobs, target, &copts, &fused, &d)) != JITKC_OK)
        return report("compile (fused)", s, d);
    printf("compiled fused variant, key %s\n", jitkc_artifact_key(fused));
    const float alpha = -0.5f;
    args = make_args(da, db, dc, N, &alpha);
    HIP_CHECK(hipMemset(dc, 0xff, N * sizeof(float)));
    failed |= launch(fused, args, stream);
    HIP_CHECK(hipMemcpy(hc, dc, N * sizeof(float), hipMemcpyDeviceToHost));
    failed |= verify("c = relu(alpha * (a + b))", hc, ha, hb, N, &alpha);
    jitkc_args_destroy(args);

    /* 5. Persist and reload: a consumer's own cache stores these two blobs under the key. */
    jitkc_artifact_code_object(fused, &co, &co_size);
    void* saved_co = malloc(co_size);
    memcpy(saved_co, co, co_size);
    const char* meta = jitkc_artifact_metadata_json(fused);
    size_t meta_size = strlen(meta) + 1;
    char* saved_meta
        = malloc(meta_size); /* not strdup: ISO C11 has none, and MSVC deprecates the POSIX name */
    memcpy(saved_meta, meta, meta_size);
    jitkc_artifact* reloaded = NULL;
    if((s = jitkc_artifact_load(saved_co, co_size, saved_meta, &reloaded, &d)) != JITKC_OK)
        return report("artifact load", s, d);
    int same_key = strcmp(jitkc_artifact_key(reloaded), jitkc_artifact_key(fused)) == 0;
    printf("reloaded artifact: key %s\n", same_key ? "matches" : "DIFFERS");
    failed |= !same_key;

    /* 6. HIP graphs: a module load is not allowed during stream capture, so the artifact is prepared on the
     *    device first; the captured launch then only enqueues the kernel (its arguments are recorded by value). */
    int device = 0;
    HIP_CHECK(hipGetDevice(&device));
    if((s = jitkc_artifact_prepare(reloaded, device, &d)) != JITKC_OK)
        return report("prepare", s, d);
    args = make_args(da, db, dc, N, &alpha);
    HIP_CHECK(hipMemset(dc, 0xff, N * sizeof(float)));
    hipGraph_t graph;
    hipGraphExec_t exec;
    HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    s = jitkc_launch(reloaded, args, stream, &d);
    HIP_CHECK(hipStreamEndCapture(stream, &graph));
    jitkc_args_destroy(args);
    if(s != JITKC_OK)
        return report("launch (graph capture)", s, d);
    HIP_CHECK(hipGraphInstantiate(&exec, graph, NULL, NULL, 0));
    HIP_CHECK(hipGraphLaunch(exec, stream));
    HIP_CHECK(hipStreamSynchronize(stream));
    HIP_CHECK(hipMemcpy(hc, dc, N * sizeof(float), hipMemcpyDeviceToHost));
    failed |= verify("graph replay of the reloaded artifact", hc, ha, hb, N, &alpha);
    HIP_CHECK(hipGraphExecDestroy(exec));
    HIP_CHECK(hipGraphDestroy(graph));
    jitkc_artifact_destroy(reloaded);
    free(saved_co);
    free(saved_meta);

    /* 7. The same inputs again: answered by the in-process artifact cache, with the same key. */
    copts.fusion_json = NULL;
    jitkc_artifact* again = NULL;
    if((s = jitkc_compile(ctx, kernel, knobs, target, &copts, &again, &d)) != JITKC_OK)
        return report("compile (again)", s, d);
    same_key = strcmp(jitkc_artifact_key(again), jitkc_artifact_key(plain)) == 0;
    printf("compiled again: key %s\n", same_key ? "matches" : "DIFFERS");
    failed |= !same_key;
    printf("worker pool: %s\n", jitkc_context_worker_stats_json(ctx));

    jitkc_artifact_destroy(again);
    jitkc_artifact_destroy(fused);
    jitkc_artifact_destroy(plain);
    jitkc_knobs_destroy(knobs);
    jitkc_kernel_destroy(kernel);
    jitkc_context_destroy(ctx);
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
