/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * tests/parity/qwen3_sampler_emit.c -- C-side emitter for the gfx1250 greedy
 * sampler instance parity harness. Selects one of the sampled
 * (logits_dtype, block_size, name, arch) configs by argv[1] (the config
 * index), builds rocke_qwen3_sampler_spec_t identically to the Python emitter
 * qwen3_sampler_emit.py, builds into a fresh IRBuilder via
 * rocke_build_qwen3_greedy_sampler_new (the C build entry), lowers via
 * rocke_lower_kernel_to_llvm (flavor AUTO, the config's arch) and prints the
 * .ll to stdout so the two outputs can be byte-compared.
 *
 * Python rejects a bad spec while the spec is being constructed
 * (Qwen3GreedySamplerSpec.__post_init__); here that is
 * rocke_qwen3_sampler_spec_validate. A rejected config prints
 * "builder error: <reason>" on stderr (no stdout, exit 1); the Python emitter
 * raises ValueError with the same text, so the gate compares the refusal
 * messages byte for byte.
 *
 * Optional argv[2] = mode: "ll" (default), "ir", "verify".
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "parity_stdio.h"
#include "rocke/instance_qwen3_sampler.h"
#include "rocke/ir.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"

/* `unit` repeated `reps` times, in storage that lives for the process. */
static const char* repeat_name(const char* unit, size_t reps)
{
    size_t n = strlen(unit);
    char* s = (char*)malloc(n * reps + 1);
    if(s == NULL)
        return "";
    for(size_t i = 0; i < reps; i++)
        memcpy(s + i * n, unit, n);
    s[n * reps] = '\0';
    return s;
}

/* Fill `spec` and `arch` for config index `idx`. Returns 0 on success, -1 if
 * unknown. */
static int make_spec(int idx, rocke_qwen3_sampler_spec_t* spec, const char** arch)
{
    *spec = rocke_qwen3_sampler_spec_default();
    *arch = "gfx1250";

    switch(idx)
    {
    case 0:
        break;
    case 1:
        spec->logits_dtype = "fp32";
        break;
    case 2:
        spec->logits_dtype = "f16";
        break;
    case 3:
        spec->logits_dtype = "bf16";
        break;
    case 4:
        spec->block_size = 32;
        break;
    case 5:
        spec->block_size = 64;
        break;
    case 6:
        spec->block_size = 128;
        break;
    case 7:
        spec->block_size = 512;
        break;
    case 8:
        spec->block_size = 1024;
        break;
    case 9:
        spec->block_size = 2048;
        break;
    case 10:
        spec->block_size = 1;
        break;
    case 11:
        spec->logits_dtype = "bf16";
        spec->block_size = 1024;
        spec->name = "rocke_qwen3_custom_sampler";
        break;
    case 12:
        *arch = "gfx950";
        break;
    case 13:
        spec->block_size = 64;
        spec->logits_dtype = "bf16";
        *arch = "gfx942";
        break;
    /* Rejected by both engines; the reason text is compared. */
    case 14:
        spec->logits_dtype = "f64";
        break;
    case 15:
        spec->block_size = 3;
        break;
    /* 0 passes the power-of-two mask in Python too: both engines build it. */
    case 16:
        spec->block_size = 0;
        break;
    case 17:
        spec->block_size = -8;
        break;
    case 18:
        spec->logits_dtype = "fp16\n";
        break;
    case 19:
        spec->name = "rocke_sampler\nx";
        break;
    case 20:
        spec->name = repeat_name("k", 1001);
        break;
    case 21:
        spec->name = repeat_name("\xc3\xa9\xe4\xb8\xad\xf0\x9f\x98\x80", 600);
        break;
    case 22:
        spec->name = repeat_name("k", 100000);
        break;
    case 23:
        spec->block_size = 1 << 30;
        break;
    default:
        return -1;
    }
    return 0;
}

int main(int argc, char** argv)
{
    rocke_parity_stdio_binary();
    if(argc < 2)
    {
        fprintf(stderr, "usage: %s <config_index 0..23> [mode]\n", argv[0]);
        return 2;
    }
    int idx = atoi(argv[1]);
    const char* mode = (argc > 2) ? argv[2] : "ll";

    if(strcmp(mode, "ll") != 0 && strcmp(mode, "ir") != 0 && strcmp(mode, "verify") != 0)
    {
        fprintf(stderr, "unknown mode %s\n", mode);
        return 2;
    }

    rocke_qwen3_sampler_spec_t spec;
    const char* arch = NULL;
    if(make_spec(idx, &spec, &arch) != 0)
    {
        fprintf(stderr, "unknown config index %d\n", idx);
        return 2;
    }

    /* The spec validator reports into a caller-owned buffer, so a long reason
     * arrives whole (the builder's own error record is a fixed
     * ROCKE_ERR_MSG_CAP field). Python raises it from the spec constructor. */
    char reason[1024];
    reason[0] = 0;
    if(!rocke_qwen3_sampler_spec_validate(&spec, reason, sizeof reason))
    {
        fprintf(stderr, "builder error: %s\n", reason);
        return 1;
    }

    /* Init IRBuilder with spec.kernel_name() and build into it. */
    rocke_ir_builder_t b;
    rocke_kernel_def_t* kernel = rocke_build_qwen3_greedy_sampler_new(&b, &spec, arch);
    if(!kernel)
    {
        const char* m = rocke_ir_builder_error(&b);
        fprintf(stderr, "builder error: %s\n", m ? m : "(no message)");
        rocke_ir_builder_free(&b);
        return 1;
    }

    if(strcmp(mode, "ir") == 0)
    {
        char* t = NULL;
        rocke_status_t st = rocke_ir_serialize(kernel, &t);
        if(st != ROCKE_OK || !t)
        {
            fprintf(stderr, "ir_serialize failed: status=%d\n", (int)st);
            rocke_ir_builder_free(&b);
            return 1;
        }
        fputs(t, stdout);
        free(t);
    }
    else if(strcmp(mode, "verify") == 0)
    {
        rocke_diag_t* d = NULL;
        size_t n = 0;
        rocke_verify(kernel, &d, &n);
        for(size_t i = 0; i < n; i++)
        {
            char* s = rocke_diag_to_string(&d[i]);
            if(s)
            {
                puts(s);
                free(s);
            }
        }
        rocke_diags_free(d, n);
    }
    else
    {
        /* mode == "ll" */
        char* llvm_text = NULL;
        rocke_status_t st
            = rocke_lower_kernel_to_llvm(kernel, ROCKE_LLVM_FLAVOR_AUTO, arch, &llvm_text);
        if(st != ROCKE_OK || !llvm_text)
        {
            fprintf(stderr, "lower failed: status=%d\n", (int)st);
            rocke_ir_builder_free(&b);
            return 1;
        }
        fputs(llvm_text, stdout);
        free(llvm_text);
    }
    rocke_ir_builder_free(&b);
    return 0;
}
