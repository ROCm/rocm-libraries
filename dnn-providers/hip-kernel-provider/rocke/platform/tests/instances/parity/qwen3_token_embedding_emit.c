/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * tests/parity/qwen3_token_embedding_emit.c -- C-side emitter for the gfx1250
 * token-embedding gather instance parity harness. Mirrors
 * qwen3_token_embedding_emit.py index for index (0..32): builds the
 * rocke_qwen3_token_embedding_spec_t of the config, then follows the Python's
 * own order of checks:
 *
 *   Qwen3TokenEmbeddingSpec(...)            rocke_qwen3_token_embedding_spec_validate
 *   build_qwen3_token_embedding: arch       rocke_qwen3_token_embedding_arch_supported
 *   build_qwen3_token_embedding: the build  rocke_build_qwen3_token_embedding_new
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
#include "rocke/instance_qwen3_token_embedding.h"
#include "rocke/ir.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"

/* Fill `spec` and `arch` for config index `idx`. Returns 0 on success, -1 if
 * unknown. */
static int make_spec(long idx, rocke_qwen3_token_embedding_spec_t* spec, const char** arch)
{
    *spec = rocke_qwen3_token_embedding_spec_default();
    *arch = "gfx1250";

    switch(idx)
    {
    case 0:
        break;
    case 1:
        spec->dtype = "fp16";
        break;
    case 2:
        spec->dtype = "f16";
        break;
    case 3:
        spec->dtype = "bf16";
        break;
    case 4:
        spec->vec = 2;
        break;
    case 5:
        spec->vec = 4;
        break;
    case 6:
        spec->vec = 8;
        break;
    case 7:
        spec->hidden = 4096;
        break;
    case 8:
        spec->hidden = 1024;
        break;
    case 9:
        spec->block_size = 64;
        break;
    case 10:
        spec->block_size = 128;
        break;
    case 11:
        spec->block_size = 512;
        break;
    case 12:
        spec->block_size = 1024;
        break;
    case 13:
        spec->name = "rocke_qwen3_embed_custom";
        break;
    case 14:
        spec->hidden = 4096;
        spec->dtype = "fp16";
        spec->vec = 8;
        spec->block_size = 1024;
        spec->name = "custom_embed";
        break;
    case 15:
        spec->hidden = 2048;
        spec->dtype = "bf16";
        spec->vec = 4;
        spec->block_size = 256;
        break;
    case 16:
        spec->hidden = 8;
        spec->vec = 8;
        break;
    case 17:
        spec->hidden = 2056;
        break;
    case 18:
        spec->hidden = 1024;
        spec->dtype = "bf16";
        spec->vec = 2;
        spec->block_size = 64;
        break;
    case 19:
        spec->hidden = 4096;
        spec->dtype = "f16";
        spec->vec = 4;
        spec->block_size = 128;
        break;
    case 20:
        spec->hidden = 6;
        spec->vec = 2;
        spec->block_size = 32;
        break;
    /* ---- Cross-arch ---- */
    case 21:
        *arch = "gfx1151";
        break;
    case 22:
        *arch = "gfx950";
        break;
    /* ---- Refusals ---- */
    case 23:
        *arch = "gfx000";
        break;
    case 24:
        spec->dtype = "fp8";
        break;
    case 25:
        spec->vec = 1;
        break;
    case 26:
        spec->hidden = 100;
        break;
    case 27:
        spec->hidden = 102;
        spec->vec = 3;
        break;
    case 28:
        spec->vec = 3;
        break;
    case 29:
        spec->dtype = "fp16\n";
        break;
    /* ---- Valid in Python: a control character in the name ---- */
    case 30:
        spec->name = "rocke_qwen3_embed\nx";
        break;
    /* ---- Valid in Python at any length ---- */
    case 31:
    {
        static char name[5001];
        memset(name, 'n', 5000);
        name[5000] = '\0';
        spec->name = name;
        break;
    }
    case 32:
    {
        static char name[3601];
        for(int i = 0; i < 400; ++i)
            memcpy(name + 9 * i, "\xc3\xa9\xe2\x98\x83\xf0\x9f\x98\x80", 9);
        name[3600] = '\0';
        spec->name = name;
        break;
    }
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
        fprintf(stderr, "usage: %s <config_index 0..32> [mode]\n", argv[0]);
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
    rocke_qwen3_token_embedding_spec_t spec;
    const char* arch = NULL;
    if(end == argv[1] || *end != '\0' || make_spec(idx, &spec, &arch) != 0)
    {
        fprintf(stderr, "unknown config index %s\n", argv[1]);
        return 1;
    }

    char reason[1024];
    reason[0] = '\0';
    if(!rocke_qwen3_token_embedding_spec_validate(&spec, reason, sizeof reason))
        return refuse(reason);
    if(!rocke_qwen3_token_embedding_arch_supported(arch, reason, sizeof reason))
        return refuse(reason);

    rocke_ir_builder_t b;
    memset(&b, 0, sizeof(b));
    rocke_kernel_def_t* kernel = rocke_build_qwen3_token_embedding_new(&b, &spec, arch);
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
