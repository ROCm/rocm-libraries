// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * tests/ir_serialize_roundtrip.c -- round-trip + verifier test for the C
 * ck.dsl.ir/v1 serializer/parser.
 *
 * For each buildable universal-GEMM config it asserts:
 *
 *   1. Round-trip lowering: lower(parse(serialize(k))) produces .ll that is
 *      byte-identical to lower(k). This is the strongest faithfulness gate:
 *      the parsed-back IR must lower to exactly the same code.
 *   2. Serialization idempotence: serialize(parse(serialize(k))) ==
 *      serialize(k), byte-for-byte.
 *   3. Verifier: rocke_verify(parse(serialize(k))) reports zero ERROR
 *      diagnostics (a real, well-formed kernel verifies clean).
 *
 * Exit 0 = all pass. Prints a per-config verdict.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rocke/instance_gemm_universal.h"
#include "rocke/ir.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_llvm.h"
#include "rocke/verify.h"

static int make_spec(int idx, rocke_gemm_universal_spec_t* spec)
{
    *spec = rocke_gemm_universal_spec_default();
    switch(idx)
    {
    case 0:
        spec->name = "test1";
        spec->tile = (rocke_gemm_tile_spec_t){.tile_m = 128,
                                              .tile_n = 128,
                                              .tile_k = 32,
                                              .warp_m = 2,
                                              .warp_n = 2,
                                              .warp_k = 1,
                                              .warp_tile_m = 16,
                                              .warp_tile_n = 16,
                                              .warp_tile_k = 16};
        spec->trait.pipeline = "compv3";
        spec->trait.epilogue = "default";
        spec->data.dtype_a = "fp16";
        spec->data.dtype_b = "fp16";
        spec->data.dtype_c = "fp16";
        spec->data.dtype_acc = "fp32";
        spec->wave_size = 64;
        spec->block_size = 256;
        spec->batched = false;
        break;
    case 3:
        spec->name = "test4";
        spec->tile = (rocke_gemm_tile_spec_t){.tile_m = 128,
                                              .tile_n = 256,
                                              .tile_k = 64,
                                              .warp_m = 4,
                                              .warp_n = 1,
                                              .warp_k = 1,
                                              .warp_tile_m = 16,
                                              .warp_tile_n = 16,
                                              .warp_tile_k = 32};
        spec->trait.pipeline = "mem";
        spec->trait.epilogue = "default";
        spec->data.dtype_a = "fp16";
        spec->wave_size = 64;
        spec->block_size = 256;
        spec->batched = false;
        break;
    case 4:
        spec->name = "test5";
        spec->tile = (rocke_gemm_tile_spec_t){.tile_m = 64,
                                              .tile_n = 64,
                                              .tile_k = 64,
                                              .warp_m = 1,
                                              .warp_n = 1,
                                              .warp_k = 1,
                                              .warp_tile_m = 16,
                                              .warp_tile_n = 16,
                                              .warp_tile_k = 16};
        spec->trait.pipeline = "compv3";
        spec->trait.epilogue = "cshuffle";
        spec->trait.chiplet_swizzle = true;
        spec->data.dtype_a = "fp16";
        spec->wave_size = 64;
        spec->block_size = 64;
        spec->batched = false;
        break;
    case 5:
        spec->name = "test6";
        spec->tile = (rocke_gemm_tile_spec_t){.tile_m = 256,
                                              .tile_n = 256,
                                              .tile_k = 128,
                                              .warp_m = 4,
                                              .warp_n = 4,
                                              .warp_k = 1,
                                              .warp_tile_m = 32,
                                              .warp_tile_n = 32,
                                              .warp_tile_k = 16};
        spec->trait.pipeline = "compv4";
        spec->trait.epilogue = "default";
        spec->trait.direct_to_lds = true;
        spec->data.dtype_a = "fp16";
        spec->wave_size = 64;
        spec->block_size = 1024;
        spec->batched = true;
        break;
    default:
        return -1;
    }
    rocke_gemm_universal_spec_finalize(spec);
    return 0;
}

static int run_one(int idx)
{
    rocke_gemm_universal_spec_t spec;
    if(make_spec(idx, &spec) != 0)
    {
        return 0; /* skip non-buildable indices */
    }

    /* Build the original kernel. rocke_build_universal_gemm_new is the
     * init-from-spec wrapper: it calls rocke_ir_builder_init on b0 itself, so the
     * test must NOT pre-init b0 (doing so would leak the first arena head block
     * when the wrapper re-inits -- caught by LeakSanitizer). */
    rocke_ir_builder_t b0;
    rocke_kernel_def_t* k0 = rocke_build_universal_gemm_new(&b0, &spec, "gfx950");
    if(!k0 || !rocke_ir_builder_ok(&b0))
    {
        fprintf(stderr, "[%d] build failed: %s\n", idx, rocke_ir_builder_error(&b0));
        rocke_ir_builder_free(&b0);
        return 1;
    }
    if(idx == 0)
    {
        rocke_attr_set_str(&b0, &k0->attrs, "scheduler_strategy", "iterative-ilp");
    }

    /* serialize(k0) */
    char* s0 = NULL;
    if(rocke_ir_serialize(k0, &s0) != ROCKE_OK || !s0)
    {
        fprintf(stderr, "[%d] serialize failed\n", idx);
        rocke_ir_builder_free(&b0);
        return 1;
    }

    /* An explicit flavor: a host test must not need an installed COMGR to choose one. */
    /* lower(k0) */
    char* ll0 = NULL;
    if(rocke_lower_kernel_to_llvm(k0, ROCKE_LLVM_FLAVOR_LLVM20, "gfx950", &ll0) != ROCKE_OK || !ll0)
    {
        fprintf(stderr, "[%d] lower(original) failed\n", idx);
        free(s0);
        rocke_ir_builder_free(&b0);
        return 1;
    }
    if(idx == 0 && strstr(ll0, "\"amdgpu-sched-strategy\"=\"iterative-ilp\"") == NULL)
    {
        fprintf(stderr, "[%d] scheduler strategy attribute missing\n", idx);
        free(s0);
        free(ll0);
        rocke_ir_builder_free(&b0);
        return 1;
    }

    /* parse(serialize(k0)) into a fresh builder */
    rocke_ir_builder_t b1;
    if(rocke_ir_builder_init(&b1, "parsed") != ROCKE_OK)
    {
        fprintf(stderr, "[%d] parse builder init failed\n", idx);
        free(s0);
        free(ll0);
        rocke_ir_builder_free(&b0);
        return 1;
    }
    rocke_kernel_def_t* k1 = NULL;
    if(rocke_ir_parse(s0, &b1, &k1) != ROCKE_OK || !k1)
    {
        fprintf(stderr, "[%d] parse failed: %s\n", idx, rocke_ir_builder_error(&b1));
        free(s0);
        free(ll0);
        rocke_ir_builder_free(&b0);
        rocke_ir_builder_free(&b1);
        return 1;
    }

    int rc = 0;

    /* (2) idempotence: serialize(parse(serialize(k0))) == serialize(k0) */
    char* s1 = NULL;
    if(rocke_ir_serialize(k1, &s1) != ROCKE_OK || !s1)
    {
        fprintf(stderr, "[%d] re-serialize failed\n", idx);
        rc = 1;
    }
    else if(strcmp(s0, s1) != 0)
    {
        fprintf(stderr, "[%d] FAIL: serialization not idempotent\n", idx);
        rc = 1;
    }

    /* (1) round-trip lowering: lower(parse(serialize(k0))) == lower(k0) */
    char* ll1 = NULL;
    if(rocke_lower_kernel_to_llvm(k1, ROCKE_LLVM_FLAVOR_LLVM20, "gfx950", &ll1) != ROCKE_OK || !ll1)
    {
        fprintf(stderr, "[%d] lower(parsed) failed\n", idx);
        rc = 1;
    }
    else if(strcmp(ll0, ll1) != 0)
    {
        fprintf(stderr, "[%d] FAIL: round-trip .ll differs from original\n", idx);
        rc = 1;
    }

    /* (3) verifier on the parsed kernel: zero ERROR diagnostics. */
    rocke_diag_t* diags = NULL;
    size_t ndiags = 0;
    if(rocke_verify(k1, &diags, &ndiags) != ROCKE_OK)
    {
        fprintf(stderr, "[%d] verify failed (OOM)\n", idx);
        rc = 1;
    }
    else
    {
        size_t nerr = 0;
        for(size_t i = 0; i < ndiags; ++i)
        {
            if(diags[i].severity == ROCKE_DIAG_ERROR)
            {
                ++nerr;
                char* s = rocke_diag_to_string(&diags[i]);
                fprintf(stderr, "[%d] verify ERROR: %s\n", idx, s ? s : "?");
                free(s);
            }
        }
        if(nerr > 0)
        {
            rc = 1;
        }
    }
    rocke_diags_free(diags, ndiags);

    if(rc == 0)
    {
        printf("PASS  [%d] %s  roundtrip+idempotent+verify-clean (.ll %zu bytes)\n",
               idx,
               spec.name,
               strlen(ll0));
    }

    free(s0);
    free(s1);
    free(ll0);
    free(ll1);
    rocke_ir_builder_free(&b0);
    rocke_ir_builder_free(&b1);
    return rc;
}

/* The kernel name's textual form (spec 1.1): a name the reader reads back as it
 * is stays bare (so every existing kernel's text is unchanged); one with a
 * newline or carriage return, a leading quote or whitespace at an end is a
 * quoted, escaped string. Expected lines are what Python writes for the same
 * names (tests/core/test_ir_serialize_kernel_name.py checks the same table). */
typedef struct
{
    const char* name;
    const char* kernel_line;
} kernel_name_case_t;

static int check_kernel_name(const char* name, const char* want_line)
{
    rocke_ir_builder_t b0;
    rocke_ir_builder_t b1;
    char* s0 = NULL;
    char* s1 = NULL;
    rocke_kernel_def_t* k1 = NULL;
    int rc = 1;
    if(rocke_ir_builder_init(&b0, name) != ROCKE_OK)
    {
        return 1;
    }
    rocke_b_ret(&b0);
    if(rocke_ir_serialize(rocke_ir_builder_kernel(&b0), &s0) == ROCKE_OK && s0)
    {
        /* the document is v2 exactly when the name is written quoted */
        const char* want_header
            = strncmp(want_line, "kernel @\"", 9) == 0 ? "ckdsl.ir v2\n" : "ckdsl.ir v1\n";
        if(strncmp(s0, want_header, strlen(want_header)) != 0)
        {
            fprintf(stderr, "FAIL header for %.40s...: want [%s]\n", name, want_header);
            free(s0);
            rocke_ir_builder_free(&b0);
            return 1;
        }
        const char* nl = strchr(s0, '\n'); /* the "ckdsl.ir v1" header ends here */
        const char* line = nl ? nl + 1 : "";
        const char* end = strstr(line, "\n  ");
        size_t n = end ? (size_t)(end - line) : strlen(line);
        /* with a quoted name the kernel line holds no raw newline, so the body
         * (indented two spaces) starts on the next line */
        if(n != strlen(want_line) || strncmp(line, want_line, n) != 0)
        {
            fprintf(stderr,
                    "FAIL kernel line for %.40s...: want [%s] got [%.*s]\n",
                    name,
                    want_line,
                    (int)n,
                    line);
        }
        else if(rocke_ir_builder_init(&b1, "x") == ROCKE_OK)
        {
            if(rocke_ir_parse(s0, &b1, &k1) == ROCKE_OK && k1 && k1->name
               && strcmp(k1->name, name) == 0 && rocke_ir_serialize(k1, &s1) == ROCKE_OK && s1
               && strcmp(s0, s1) == 0)
            {
                rc = 0;
            }
            else
            {
                fprintf(stderr, "FAIL name does not round-trip: %.40s...\n", name);
            }
            rocke_ir_builder_free(&b1);
        }
    }
    free(s0);
    free(s1);
    rocke_ir_builder_free(&b0);
    return rc;
}

/* Documents are independent: the version a parse reads comes from that
 * document's header alone. A v1 document whose string holds `\r` reads the
 * letter r (v1 has no \r escape); a v2 document with a quoted name and a string
 * holding `\r` reads a carriage return; in every order, many times over. */
static int check_alt_doc(bool v2)
{
    static const char* const tail
        = "\n  params {\n  }\n  region @entry {\n    cf.return (  )\n  }\n}\n";
    char doc[512];
    if(v2)
        snprintf(doc,
                 sizeof doc,
                 "ckdsl.ir v2\nkernel @\"a\\rb\\nc\" {\n  attrs { note = s:\"p\\rq\" }%s",
                 tail);
    else
        snprintf(doc,
                 sizeof doc,
                 "ckdsl.ir v1\nkernel @plain {\n  attrs { note = s:\"x\\ray\" }%s",
                 tail);
    rocke_ir_builder_t b;
    rocke_kernel_def_t* k = NULL;
    int rc = 1;
    if(rocke_ir_builder_init(&b, "x") == ROCKE_OK)
    {
        if(rocke_ir_parse(doc, &b, &k) == ROCKE_OK && k && k->name)
        {
            const rocke_attr_value_t* note = rocke_attr_get(&k->attrs, "note");
            const char* want_name = v2 ? "a\rb\nc" : "plain";
            const char* want_note = v2 ? "p\rq" : "xray";
            if(strcmp(k->name, want_name) == 0 && note && note->u.s
               && strcmp(note->u.s, want_note) == 0)
                rc = 0;
        }
        rocke_ir_builder_free(&b);
    }
    if(rc)
        fprintf(stderr, "FAIL alternating documents: %s document read wrongly\n", v2 ? "v2" : "v1");
    return rc;
}

static int run_alternating_versions(void)
{
    static const bool orders[4][4] = {{false, true, false, true},
                                      {true, false, true, false},
                                      {false, false, true, true},
                                      {true, true, false, false}};
    int rc = 0;
    for(int rep = 0; rep < 50; ++rep)
        for(const auto& order : orders)
            for(bool v2 : order)
                rc |= check_alt_doc(v2);
    return rc;
}

/* Versions: an ordinary document is v1 byte for byte; a v1 reader rules apply to
 * a v1 header (the quoted form is the bare text); an unknown version is refused. */
static int run_versions(void)
{
    int rc = 0;
    rocke_ir_builder_t b;
    rocke_kernel_def_t* k = NULL;
    char* t = NULL;
    if(rocke_ir_builder_init(&b, "plain") != ROCKE_OK)
    {
        return 1;
    }
    rocke_b_ret(&b);
    if(rocke_ir_serialize(rocke_ir_builder_kernel(&b), &t) != ROCKE_OK || !t
       || strcmp(t,
                 "ckdsl.ir v1\nkernel @plain {\n  params {\n  }\n  region @entry {\n    "
                 "cf.return (  )\n  }\n}\n")
              != 0)
    {
        fprintf(stderr, "FAIL an ordinary kernel is not the v1 text it always was\n");
        rc = 1;
    }
    free(t);
    rocke_ir_builder_free(&b);

    static const char* const doc_tail
        = "\n  params {\n  }\n  region @entry {\n    cf.return (  )\n  }\n}\n";
    char doc[512];
    snprintf(doc, sizeof doc, "ckdsl.ir v1\nkernel @\"a\\nb\" {%s", doc_tail);
    if(rocke_ir_builder_init(&b, "x") == ROCKE_OK)
    {
        if(rocke_ir_parse(doc, &b, &k) != ROCKE_OK || !k || strcmp(k->name, "\"a\\nb\"") != 0)
        {
            fprintf(stderr, "FAIL a v1 document reads the name as the bare text\n");
            rc = 1;
        }
        rocke_ir_builder_free(&b);
    }
    const char* const bad[] = {"v0", "v3", "v10", "V1"};
    for(size_t i = 0; i < sizeof bad / sizeof bad[0]; ++i)
    {
        snprintf(doc, sizeof doc, "ckdsl.ir %s\nkernel @k {%s", bad[i], doc_tail);
        k = NULL;
        if(rocke_ir_builder_init(&b, "x") == ROCKE_OK)
        {
            if(rocke_ir_parse(doc, &b, &k) == ROCKE_OK)
            {
                fprintf(stderr, "FAIL version %s is accepted\n", bad[i]);
                rc = 1;
            }
            rocke_ir_builder_free(&b);
        }
    }
    rc |= run_alternating_versions();
    return rc;
}

static int run_kernel_names(void)
{
    static char long_name[5001];
    static char long_line[5100];
    memset(long_name, 'x', 5000);
    snprintf(long_line, sizeof long_line, "kernel @%s {", long_name);
    const kernel_name_case_t cases[] = {
        {"k", "kernel @k {"},
        {"a\nb", "kernel @\"a\\nb\" {"},
        {"a\r\nb", "kernel @\"a\\r\\nb\" {"},
        {"a\tb", "kernel @a\tb {"},
        {"q\"x", "kernel @q\"x {"},
        {"\"lead", "kernel @\"\\\"lead\" {"},
        {"\\x", "kernel @\\x {"},
        {"max_workgroup_size = i:1", "kernel @max_workgroup_size = i:1 {"},
        {"x\nattrs { max_workgroup_size = i:1 }\n",
         "kernel @\"x\\nattrs { max_workgroup_size = i:1 }\\n\" {"},
        {" sp ", "kernel @\" sp \" {"},
        {"a\x0b"
         "b",
         "kernel @a\x0b"
         "b {"},
        {"a\xe2\x80\xa8"
         "b",
         "kernel @a\xe2\x80\xa8"
         "b {"},
        {"\xc2\xa0nb", "kernel @\"\xc2\xa0nb\" {"},
        {"nb\xe3\x80\x80", "kernel @\"nb\xe3\x80\x80\" {"},
        {"\xc3\xa9\xe2\x98\x83x", "kernel @\xc3\xa9\xe2\x98\x83x {"},
        {"a{ b }", "kernel @a{ b } {"},
        {long_name, long_line},
    };
    int rc = run_versions();
    for(size_t i = 0; i < sizeof cases / sizeof cases[0]; ++i)
    {
        rc |= check_kernel_name(cases[i].name, cases[i].kernel_line);
    }
    if(rc == 0)
    {
        printf(">> KERNEL NAME ROUND-TRIP CHECKS PASSED (%zu names)\n",
               sizeof cases / sizeof cases[0]);
    }
    return rc;
}

int main(void)
{
    int rc = 0;
    int ran = 0;
    for(int i = 0; i < 7; ++i)
    {
        rocke_gemm_universal_spec_t s;
        if(make_spec(i, &s) != 0)
        {
            continue;
        }
        ran++;
        rc |= run_one(i);
    }
    rc |= run_kernel_names();
    if(rc == 0)
    {
        printf(">> ALL ROUND-TRIP / VERIFY CHECKS PASSED (%d configs)\n", ran);
    }
    else
    {
        printf(">> ROUND-TRIP / VERIFY FAILURES PRESENT\n");
    }
    return rc;
}
