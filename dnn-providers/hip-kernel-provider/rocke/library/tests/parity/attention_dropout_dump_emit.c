/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * C emitter of the attention dropout dump parity pair: builds config argv[1]
 * with rocke_build_attention_dropout_dump_new and prints its LLVM IR (or
 * serialized IR / verifier diagnostics), byte-compared with
 * attention_dropout_dump_emit.py.
 *
 * Config index table (in step with the Python emitter):
 *   0  gfx942
 *   1  gfx950
 *   2  gfx90a (rejected by both engines: no dump kernel there)
 *   3  gfx950, block_threads 128
 *   4  gfx942, block_threads 96 (rejected by both engines: not a power of two)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "parity_stdio.h"
#include "rocke/instance_attention_dropout_dump.h"
#include "rocke/ir.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"

int main(int argc, char** argv)
{
    rocke_parity_stdio_binary();
    if(argc < 2)
    {
        fprintf(stderr, "usage: %s <config_index> [ll|ir|verify]\n", argv[0]);
        return 2;
    }
    int idx = atoi(argv[1]);
    const char* mode = (argc > 2) ? argv[2] : "ll";

    static const char* const kArchs[] = {"gfx942", "gfx950", "gfx90a", "gfx950", "gfx942"};
    static const int kBlockThreads[] = {ROCKE_ATTENTION_DROPOUT_DUMP_BLOCK_THREADS,
                                        ROCKE_ATTENTION_DROPOUT_DUMP_BLOCK_THREADS,
                                        ROCKE_ATTENTION_DROPOUT_DUMP_BLOCK_THREADS,
                                        128,
                                        96};
    if(idx < 0 || idx >= (int)(sizeof(kArchs) / sizeof(kArchs[0])))
    {
        fprintf(stderr, "unknown config index %d\n", idx);
        return 2;
    }
    const char* arch = kArchs[idx];
    rocke_attention_dropout_dump_spec_t spec;
    spec.block_threads = kBlockThreads[idx];

    rocke_ir_builder_t b;
    rocke_kernel_def_t* kernel = rocke_build_attention_dropout_dump_new(&b, &spec, arch);
    if(kernel == NULL)
    {
        const char* m = rocke_ir_builder_error(&b);
        fprintf(stderr, "build failed: %s\n", m ? m : "(no message)");
        rocke_ir_builder_free(&b);
        return 1;
    }

    int ret = 0;
    if(strcmp(mode, "ll") == 0)
    {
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
    else if(strcmp(mode, "ir") == 0)
    {
        char* ir_text = NULL;
        rocke_status_t st = rocke_ir_serialize(kernel, &ir_text);
        if(st != ROCKE_OK || !ir_text)
        {
            fprintf(stderr, "serialize failed: status=%d\n", (int)st);
            rocke_ir_builder_free(&b);
            return 1;
        }
        fputs(ir_text, stdout);
        free(ir_text);
    }
    else if(strcmp(mode, "verify") == 0)
    {
        rocke_diag_t* diags = NULL;
        size_t ndiag = 0;
        rocke_verify(kernel, &diags, &ndiag);
        for(size_t i = 0; i < ndiag; i++)
        {
            char* s = rocke_diag_to_string(&diags[i]);
            if(s)
            {
                fputs(s, stdout);
                fputc('\n', stdout);
                free(s);
            }
        }
        rocke_diags_free(diags, ndiag);
    }
    else
    {
        fprintf(stderr, "unknown mode '%s' (expected ll|ir|verify)\n", mode);
        ret = 2;
    }

    rocke_ir_builder_free(&b);
    return ret;
}
