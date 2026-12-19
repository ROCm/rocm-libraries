/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * tests/parity/qwen3_qk_norm_rope_emit.c -- C-side emitter for the gfx1250
 * fused QK-norm + RoPE instance parity harness. Mirrors
 * qwen3_qk_norm_rope_emit.py index for index (0..36): builds the
 * rocke_qwen3_qk_norm_rope_spec_t of the config, then follows the Python's own
 * order of checks:
 *
 *   Qwen3QkNormRopeSpec(...)              rocke_qwen3_qk_norm_rope_spec_validate
 *   build_qwen3_qk_norm_rope: arch        rocke_qwen3_qk_norm_rope_arch_supported
 *   build_qwen3_qk_norm_rope: the build   rocke_build_qwen3_qk_norm_rope_new
 *
 * The first two report into a caller-owned buffer, so a long reason (the
 * unknown-arch list is 289 chars) arrives whole; the builder's own error
 * record is a fixed ROCKE_ERR_MSG_CAP field and would cut it. A refusal is
 * printed as "builder error: <message>" on stderr with no stdout; the Python
 * emitter raises the same message, so the gate compares the text byte for byte.
 *
 * Optional argv[2] = mode: "ll" (default), "ir", "verify".
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "parity_stdio.h"
#include "rocke/instance_qwen3_qk_norm_rope.h"
#include "rocke/ir.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"

/* Fill `spec` and `arch` for config index `idx`. Returns 0 on success, -1 if
 * unknown. */
static int make_spec(long idx, rocke_qwen3_qk_norm_rope_spec_t* spec, const char** arch)
{
    *spec = rocke_qwen3_qk_norm_rope_spec_default();
    spec->num_heads = 32;
    *arch = "gfx1250";

    switch(idx)
    {
    case 0:
        break;
    case 1:
        spec->num_heads = 4;
        break;
    case 2:
        spec->num_heads = 1;
        break;
    case 3:
        spec->dtype = "fp16";
        break;
    case 4:
        spec->dtype = "f16";
        break;
    case 5:
        spec->rope_layout = "interleaved";
        break;
    case 6:
        spec->num_heads = 8;
        spec->head_dim = 2;
        break;
    case 7:
        spec->num_heads = 8;
        spec->head_dim = 32;
        break;
    case 8:
        spec->head_dim = 128;
        break;
    case 9:
        spec->eps = 1e-5;
        break;
    case 10:
        spec->eps = 0.0;
        break;
    case 11:
        spec->block_size = 1;
        break;
    case 12:
        spec->block_size = 32;
        break;
    case 13:
        spec->block_size = 128;
        break;
    case 14:
        spec->block_size = 256;
        break;
    case 15:
        spec->block_size = 1024;
        break;
    case 16:
        spec->name = "rocke_qwen3_custom_qk";
        break;
    /* A control character in the name builds fine in Python. */
    case 17:
        spec->name = "rocke_qk\nx";
        break;
    case 18:
        spec->num_heads = 4;
        spec->head_dim = 128;
        spec->dtype = "fp16";
        spec->eps = 1e-5;
        spec->rope_layout = "interleaved";
        spec->block_size = 128;
        break;
    case 19:
        spec->num_heads = 1;
        spec->head_dim = 2;
        spec->dtype = "f16";
        spec->rope_layout = "interleaved";
        spec->block_size = 1;
        break;
    case 20:
        spec->head_dim = 128;
        spec->block_size = 256;
        break;
    case 21:
        spec->num_heads = 3;
        spec->head_dim = 96;
        spec->dtype = "fp16";
        spec->block_size = 96;
        break;
    case 22:
        *arch = "gfx950";
        break;
    case 23:
        spec->num_heads = 4;
        spec->dtype = "fp16";
        spec->rope_layout = "interleaved";
        *arch = "gfx942";
        break;
    /* ---- Refusals ---- */
    case 24:
        spec->dtype = "f32";
        break;
    case 25:
        spec->dtype = "fp16\n";
        break;
    case 26:
        spec->head_dim = 0;
        break;
    case 27:
        spec->head_dim = -64;
        break;
    case 28:
        spec->head_dim = 63;
        break;
    case 29:
        spec->num_heads = 0;
        break;
    case 30:
        spec->num_heads = -4;
        break;
    case 31:
        spec->rope_layout = "neox";
        break;
    case 32:
        spec->rope_layout = "half\n";
        break;
    case 33:
        spec->dtype = "";
        break;
    case 34:
        spec->dtype = "BF16";
        break;
    case 35:
        *arch = "gfx000";
        break;
    case 36:
        spec->num_heads = 4;
        spec->dtype = "fp16";
        *arch = "";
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
        fprintf(stderr, "usage: %s <config_index 0..36> [mode]\n", argv[0]);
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
    rocke_qwen3_qk_norm_rope_spec_t spec;
    const char* arch = NULL;
    if(end == argv[1] || *end != '\0' || make_spec(idx, &spec, &arch) != 0)
    {
        fprintf(stderr, "unknown config index %s\n", argv[1]);
        return 1;
    }

    char reason[1024];
    reason[0] = '\0';
    if(!rocke_qwen3_qk_norm_rope_spec_validate(&spec, reason, sizeof reason))
        return refuse(reason);
    if(!rocke_qwen3_qk_norm_rope_arch_supported(arch, reason, sizeof reason))
        return refuse(reason);

    rocke_ir_builder_t b;
    memset(&b, 0, sizeof(b));
    rocke_kernel_def_t* kernel = rocke_build_qwen3_qk_norm_rope_new(&b, &spec, arch);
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
                  : rocke_lower_kernel_to_llvm(kernel, ROCKE_LLVM_FLAVOR_AUTO, arch, &text);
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
