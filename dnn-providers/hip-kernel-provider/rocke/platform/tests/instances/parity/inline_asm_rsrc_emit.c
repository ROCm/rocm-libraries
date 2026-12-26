/* Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 * tests/parity/inline_asm_rsrc_emit.c -- C-side emitter for a buffer resource
 * passed to inline asm. Builds each kernel identically to
 * inline_asm_rsrc_emit.py so run_diff.py can byte-compare the two engines'
 * .ll; see that file for the config rationale.
 *
 * arch is per-config (see CONFIGS), flavor = AUTO (matches the Python side).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "parity_stdio.h"
#include "rocke/ir.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"

typedef struct rsrc_config
{
    int n_rsrc; /* resources passed to asm: 1 or 2 */
    int plain; /* a plain <4 x i32> operand beside them */
    int kernarg_size; /* the resource is sized by an i32 kernarg */
    const char* arch;
} rsrc_config_t;

static const rsrc_config_t CONFIGS[] = {
    {1, 0, 0, "gfx942"},
    {2, 1, 0, "gfx950"},
    {1, 0, 1, "gfx950"},
};

static const int NUM_CONFIGS = (int)(sizeof(CONFIGS) / sizeof(CONFIGS[0]));

static const char* const LOAD = "buffer_load_dword $0, $1, $2, 0 offen";

static rocke_value_t* ptr_param(rocke_ir_builder_t* b, const char* name, bool readonly)
{
    rocke_param_opts_t o;
    memset(&o, 0, sizeof(o));
    o.noalias = true;
    o.noalias_set = true;
    if(readonly)
    {
        o.readonly = true;
        o.readonly_set = true;
    }
    o.align = 16;
    o.align_set = true;
    return rocke_b_param(b, name, rocke_ptr_type(b, rocke_f32(), "global"), &o);
}

/* One builder call per statement, in the Python emitter's order, so both
 * engines assign the same SSA ids. */
static void build(rocke_ir_builder_t* b, const rsrc_config_t* c)
{
    rocke_value_t* src = ptr_param(b, "S", true);
    rocke_value_t* dst = ptr_param(b, "D", false);
    rocke_value_t* nbytes = c->kernarg_size ? rocke_b_param(b, "n_bytes", rocke_i32(), NULL)
                                            : rocke_b_const_i32(b, 256);
    rocke_value_t* rsrc = rocke_b_buffer_rsrc(b, src, nbytes);
    rocke_value_t* tid = rocke_b_thread_id_x(b);
    rocke_value_t* four = rocke_b_const_i32(b, 4);
    rocke_value_t* voff = rocke_b_mul(b, tid, four);
    rocke_inline_asm_opts_t opts;
    memset(&opts, 0, sizeof(opts));
    opts.sideeffect = true;
    opts.sideeffect_set = true;
    rocke_value_t* load_ops[2] = {voff, rsrc};
    const rocke_type_t* i32_t = rocke_i32();
    rocke_op_t* load
        = rocke_b_inline_asm(b, LOAD, "=v,v,s,~{memory}", load_ops, 2, &i32_t, 1, &opts);
    rocke_value_t* v = load ? load->results[0] : NULL;
    if(c->n_rsrc == 2)
    {
        rocke_value_t* out = rocke_b_buffer_rsrc(b, dst, nbytes);
        rocke_value_t* ops[4] = {v, voff, out, NULL};
        int n_ops = 3;
        const char* constraints = "v,v,s,~{memory}";
        const char* tmpl = "buffer_store_dword $0, $1, $2, 0 offen";
        if(c->plain)
        {
            ops[n_ops++] = rocke_b_zero_vec(b, rocke_i32(), 4);
            constraints = "v,v,s,s,~{memory}";
            tmpl = "buffer_store_dword $0, $1, $2, 0 offen ; $3";
        }
        rocke_b_inline_asm(b, tmpl, constraints, ops, n_ops, NULL, 0, &opts);
    }
    else
    {
        rocke_value_t* f = rocke_b_bitcast(b, v, rocke_f32());
        rocke_b_global_store_vN(b, dst, voff, f, 1, 0);
    }
    rocke_b_ret(b);
}

int main(int argc, char** argv)
{
    rocke_parity_stdio_binary();
    if(argc < 2)
    {
        fprintf(
            stderr, "usage: %s <config_index 0..%d> [ll|ir|verify]\n", argv[0], NUM_CONFIGS - 1);
        return 2;
    }
    int idx = atoi(argv[1]);
    const char* mode = (argc > 2) ? argv[2] : "ll";

    if(strcmp(mode, "ll") != 0 && strcmp(mode, "ir") != 0 && strcmp(mode, "verify") != 0)
    {
        fprintf(stderr, "unknown mode %s\n", mode);
        return 2;
    }
    if(idx < 0 || idx >= NUM_CONFIGS)
    {
        fprintf(stderr, "unknown config index %d\n", idx);
        return 2;
    }

    rocke_ir_builder_t b;
    if(rocke_ir_builder_init(&b, "inline_asm_rsrc") != ROCKE_OK)
    {
        fprintf(stderr, "builder init failed\n");
        return 1;
    }
    /* Python: b.kernel.attrs["max_workgroup_size"] = 64 */
    rocke_attr_set_int(&b, &b.kernel->attrs, "max_workgroup_size", 64);
    build(&b, &CONFIGS[idx]);

    if(!rocke_ir_builder_ok(&b))
    {
        fprintf(stderr, "builder error: %s\n", rocke_ir_builder_error(&b));
        rocke_ir_builder_free(&b);
        return 1;
    }

    rocke_kernel_def_t* kernel = rocke_ir_builder_kernel(&b);
    if(strcmp(mode, "ll") == 0)
    {
        char* llvm_text = NULL;
        char err[ROCKE_ERR_MSG_CAP];
        err[0] = 0;
        rocke_status_t st = rocke_lower_kernel_to_llvm_ex(
            kernel, ROCKE_LLVM_FLAVOR_AUTO, CONFIGS[idx].arch, &llvm_text, err, sizeof err);
        if(st != ROCKE_OK || !llvm_text)
        {
            fprintf(stderr, "lower failed: status=%d err=%s\n", (int)st, err);
            rocke_ir_builder_free(&b);
            return 1;
        }
        fputs(llvm_text, stdout);
        free(llvm_text);
    }
    else if(strcmp(mode, "ir") == 0)
    {
        char* text = NULL;
        rocke_status_t st = rocke_ir_serialize(kernel, &text);
        if(st != ROCKE_OK || !text)
        {
            fprintf(stderr, "serialize failed: status=%d\n", (int)st);
            rocke_ir_builder_free(&b);
            return 1;
        }
        fputs(text, stdout);
        free(text);
    }
    else
    { /* verify */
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

    rocke_ir_builder_free(&b);
    return 0;
}
