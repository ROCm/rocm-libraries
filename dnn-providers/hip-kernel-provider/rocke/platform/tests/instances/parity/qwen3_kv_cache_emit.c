/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * tests/parity/qwen3_kv_cache_emit.c -- C-side emitter for the gfx1250 Qwen3
 * KV-cache instance parity harness. Mirrors qwen3_kv_cache_emit.py index for
 * index (0..28): builds the spec of the config (a Qwen3KvDequantSpec twin for
 * the dequant smoke, a Qwen3KvAppendRopeSpec twin for the append + RoPE
 * kernel), then follows the Python's own order of checks:
 *
 *   Qwen3Kv...Spec(...)                  rocke_qwen3_kv_cache_<spec>_validate
 *   build_qwen3_kv_*: _require_gfx1250   rocke_qwen3_kv_cache_arch_supported
 *   build_qwen3_kv_*: the build          rocke_build_qwen3_kv_<builder>_new
 *
 * The first two report into a caller-owned buffer, so a long reason arrives
 * whole; the builder's own error record is a fixed ROCKE_ERR_MSG_CAP field and
 * would cut it. A refusal is printed as "builder error: <message>" on stderr
 * with no stdout; the Python emitter raises the same message, so the gate
 * compares the text byte for byte.
 *
 * Optional argv[2] = mode: "ll" (default), "ir", "verify".
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "parity_stdio.h"
#include "rocke/instance_qwen3_kv_cache.h"
#include "rocke/ir.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"

typedef struct
{
    int is_dequant;
    rocke_qwen3_kv_cache_dequant_spec_t dequant;
    rocke_qwen3_kv_cache_append_rope_spec_t append;
    const char* arch;
} config_t;

static void dequant(config_t* c, const char* kv)
{
    c->is_dequant = 1;
    c->dequant = rocke_qwen3_kv_cache_dequant_spec_default();
    c->dequant.kv_storage_dtype = kv;
}

/* Fill `c` for config index `idx`. Returns 0 on success, -1 if unknown. */
static int make_config(long idx, config_t* c)
{
    c->is_dequant = 0;
    c->append = rocke_qwen3_kv_cache_append_rope_spec_default();
    c->arch = "gfx1250";

    switch(idx)
    {
    case 0:
        dequant(c, "fp8e4m3");
        break;
    case 1:
        dequant(c, "fp8e4m3");
        c->dequant.output_dtype = "fp16";
        break;
    case 2:
        dequant(c, "bf8e5m2");
        break;
    case 3:
        dequant(c, "bf8e5m2");
        c->dequant.output_dtype = "fp16";
        break;
    case 4:
        c->append.input_dtype = "fp16";
        c->append.kv_storage_dtype = "bf16";
        break;
    case 5:
        c->append.input_dtype = "fp16";
        c->append.kv_storage_dtype = "fp8e4m3";
        break;
    case 6:
        c->append.input_dtype = "fp16";
        c->append.kv_storage_dtype = "bf8e5m2";
        break;
    case 7:
        c->append.input_dtype = "bf16";
        c->append.kv_storage_dtype = "bf16";
        break;
    case 8:
        c->append.input_dtype = "bf16";
        c->append.kv_storage_dtype = "fp8e4m3";
        break;
    case 9:
        c->append.input_dtype = "bf16";
        c->append.kv_storage_dtype = "bf8e5m2";
        break;
    case 10:
        c->append.input_dtype = "fp16";
        c->append.use_rope = false;
        break;
    case 11:
        c->append.input_dtype = "bf16";
        c->append.use_rope = false;
        break;
    case 12:
        c->append.input_dtype = "fp16";
        c->append.kv_storage_dtype = "fp8e4m3";
        c->append.use_rope = false;
        break;
    case 13:
        c->append.input_dtype = "bf16";
        c->append.kv_storage_dtype = "bf8e5m2";
        c->append.use_rope = false;
        break;
    case 14:
        c->append.input_dtype = "fp16";
        c->append.kv_storage_dtype = "fp8e4m3";
        c->append.use_rope = true;
        break;
    case 15:
        c->append.input_dtype = "bf16";
        c->append.kv_storage_dtype = "bf8e5m2";
        c->append.use_rope = true;
        break;
    case 16:
        c->append.name = "rocke_qwen3_kv_custom";
        break;
    case 17:
        dequant(c, "fp8e4m3");
        c->dequant.name = "rocke_qwen3_kv_custom";
        break;
    /* ---- Refusals: a foreign arch ---- */
    case 18:
        c->arch = "gfx950";
        break;
    case 19:
        c->arch = "gfx1151";
        break;
    case 20:
        dequant(c, "fp8e4m3");
        c->arch = "gfx1151";
        break;
    /* ---- Refusals: the validators ---- */
    case 21:
        dequant(c, "fp16\n");
        break;
    case 22:
        dequant(c, "fp16");
        break;
    case 23:
        dequant(c, "fp8e4m3");
        c->dequant.output_dtype = "f32";
        break;
    case 24:
        dequant(c, "fp8e4m3");
        c->dequant.head_dim = 32;
        break;
    case 25:
        c->append.input_dtype = "fp16\n";
        break;
    case 26:
        c->append.input_dtype = "fp32";
        break;
    case 27:
        c->append.head_dim = 128;
        break;
    case 28:
        c->append.block_size = 32;
        break;
    default:
        return -1;
    }
    return 0;
}

static int refuse(const char* message)
{
    fprintf(stderr, "builder error: %s\n", message ? message : "(no message)");
    return 1;
}

int main(int argc, char** argv)
{
    rocke_parity_stdio_binary();
    if(argc < 2 || argc > 3)
    {
        fprintf(stderr, "usage: %s <config_index 0..28> [mode]\n", argv[0]);
        return 2;
    }
    const char* mode = argc == 3 ? argv[2] : "ll";
    if(strcmp(mode, "ll") != 0 && strcmp(mode, "ir") != 0 && strcmp(mode, "verify") != 0)
    {
        fprintf(stderr, "unknown mode %s\n", mode);
        return 2;
    }
    char* end = NULL;
    long idx = strtol(argv[1], &end, 10);
    config_t cfg;
    if(end == argv[1] || *end != '\0' || make_config(idx, &cfg) != 0)
    {
        fprintf(stderr, "unknown config index %s\n", argv[1]);
        return 1;
    }

    char reason[1024];
    reason[0] = '\0';
    const int valid
        = cfg.is_dequant
              ? rocke_qwen3_kv_cache_dequant_spec_validate(&cfg.dequant, reason, sizeof reason)
              : rocke_qwen3_kv_cache_append_rope_spec_validate(&cfg.append, reason, sizeof reason);
    if(!valid)
        return refuse(reason);
    if(!rocke_qwen3_kv_cache_arch_supported(cfg.arch, reason, sizeof reason))
        return refuse(reason);

    rocke_ir_builder_t b;
    memset(&b, 0, sizeof(b));
    rocke_kernel_def_t* kernel
        = cfg.is_dequant ? rocke_build_qwen3_kv_dequant_smoke_new(&b, &cfg.dequant, cfg.arch)
                         : rocke_build_qwen3_kv_append_rope_new(&b, &cfg.append, cfg.arch);
    if(!kernel)
    {
        int rc = refuse(rocke_ir_builder_error(&b));
        rocke_ir_builder_free(&b);
        return rc;
    }

    int rc = 0;
    if(strcmp(mode, "verify") == 0)
    {
        rocke_diag_t* d = NULL;
        size_t n = 0;
        rocke_verify(kernel, &d, &n);
        for(size_t i = 0; i < n; i++)
        {
            char* s = rocke_diag_to_string(&d[i]);
            if(s)
                puts(s);
            else
                rc = 1;
            free(s);
        }
        rocke_diags_free(d, n);
    }
    else
    {
        char* text = NULL;
        rocke_status_t st
            = strcmp(mode, "ir") == 0
                  ? rocke_ir_serialize(kernel, &text)
                  : rocke_lower_kernel_to_llvm(kernel, ROCKE_LLVM_FLAVOR_AUTO, cfg.arch, &text);
        if(st == ROCKE_OK && text)
            fputs(text, stdout);
        else
        {
            fprintf(stderr, "%s emission failed: status=%d\n", mode, (int)st);
            rc = 1;
        }
        free(text);
    }
    rocke_ir_builder_free(&b);
    return rc;
}
