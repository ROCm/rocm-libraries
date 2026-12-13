// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * tests/core/test_flag_wait_ordering.cpp --
 * rocke_b_global_flag_wait_ge_bounded and its two lowerers (HIP and LLVM).
 *
 *  - The builder accepts the load-legal orderings {monotonic, acquire,
 *    seq_cst} and refuses release / acq_rel / anything else, and refuses a
 *    constant max_polls < 1 (the flag is always polled at least once).
 *  - Both lowerers keep seq_cst (HIP __ATOMIC_SEQ_CST, LLVM `seq_cst`) and
 *    refuse an ordering that reached them on unverified IR instead of
 *    weakening it (HIP) or printing it into invalid IR (LLVM).
 *
 * tests/core/test_flag_wait_bounded.py pins the Python side with the same
 * contract.
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "rocke/error_boundary.hpp"
#include "rocke/ir.h"
#include "rocke/ir_serialize.h"
#include "rocke/lower_hip.h"
#include "rocke/lower_llvm.h"
#include "rocke/strbuf.h"

namespace
{

int failures = 0;

void expect(bool ok, const std::string& what)
{
    if(!ok)
    {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

bool has(const std::string& s, const char* sub)
{
    return s.find(sub) != std::string::npos;
}

/* Build the probe kernel; returns "" and sets *serialized on success, else the
 * builder's error text. */
std::string build(const char* ordering, int max_polls, std::string* serialized)
{
    rocke_ir_builder_t b = {};
    std::string err;
    if(rocke_ir_builder_init(&b, "flag_wait_ordering") != ROCKE_OK)
        return "builder init failed";
    rocke_value_t* res = ckc::guard_builder(&b, [&]() -> rocke_value_t* {
        rocke_value_t* flags
            = rocke_b_param(&b, "flags", rocke_ptr_type(&b, rocke_i32(), "global"), NULL);
        rocke_value_t* seen = rocke_b_global_flag_wait_ge_bounded(&b,
                                                                  flags,
                                                                  rocke_b_const_i32(&b, 0),
                                                                  rocke_b_const_i32(&b, 2),
                                                                  rocke_b_const_i32(&b, max_polls),
                                                                  "agent",
                                                                  ordering);
        if(!seen)
            return NULL;
        rocke_b_global_store(&b, flags, rocke_b_const_i32(&b, 1), seen, 0);
        rocke_b_ret(&b);
        return seen;
    });
    if(res == NULL || !rocke_ir_builder_ok(&b))
    {
        const char* m = rocke_ir_builder_error(&b);
        err = (m != NULL && m[0] != '\0') ? m : "failed without a message";
    }
    else
    {
        char* text = nullptr;
        if(rocke_ir_serialize(rocke_ir_builder_kernel(&b), &text) == ROCKE_OK && text)
            *serialized = text;
        std::free(text);
    }
    rocke_ir_builder_free(&b);
    return err;
}

/* Replace the one "acquire" of a serialized acquire kernel (the probe has no
 * other) with `ordering`: IR that never went through the builder. */
std::string with_ordering(const std::string& acquire_text, const char* ordering)
{
    size_t at = acquire_text.find("acquire");
    expect(at != std::string::npos && acquire_text.find("acquire", at + 1) == std::string::npos,
           "serialized probe holds exactly one 'acquire'");
    std::string out = acquire_text;
    if(at != std::string::npos)
        out.replace(at, 7, ordering);
    return out;
}

struct lowered
{
    rocke_status_t status;
    std::string text;
    std::string message;
};

lowered lower_hip(const std::string& ir)
{
    char* text = nullptr;
    char* message = nullptr;
    rocke_status_t st
        = rocke_lower_serialized_ir_to_hip_text(ir.c_str(), "gfx950", &text, &message);
    lowered r{st, text ? text : "", message ? message : ""};
    rocke_text_free(text);
    rocke_text_free(message);
    return r;
}

lowered lower_llvm(const std::string& ir)
{
    char* text = nullptr;
    char* message = nullptr;
    rocke_status_t st = rocke_lower_serialized_ir_to_llvm(
        ir.c_str(), "gfx950", ROCKE_LLVM_FLAVOR_LLVM22, &text, &message);
    lowered r{st, text ? text : "", message ? message : ""};
    rocke_text_free(text);
    rocke_text_free(message);
    return r;
}

} // namespace

int main()
{
    std::string acquire_ir;
    std::string err = build("acquire", 1000, &acquire_ir);
    expect(err.empty() && !acquire_ir.empty(), "acquire / 1000 builds: " + err);

    /* builder: legal orderings and a one-poll budget are accepted */
    for(const char* ord : {"monotonic", "acquire", "seq_cst"})
    {
        std::string ir;
        err = build(ord, 1, &ir);
        expect(err.empty(), std::string(ord) + " / max_polls 1 refused: " + err);
    }
    /* builder: orderings a load cannot carry */
    for(const char* ord : {"release", "acq_rel", "relaxed"})
    {
        std::string ir;
        err = build(ord, 1000, &ir);
        expect(has(err, "unknown flag wait ordering"),
               std::string(ord) + ": error '" + err + "' lacks 'unknown flag wait ordering'");
    }
    /* builder: a constant max_polls < 1 */
    for(int polls : {0, -3})
    {
        std::string ir;
        err = build("acquire", polls, &ir);
        expect(has(err, "constant max_polls must be >= 1"),
               "max_polls " + std::to_string(polls) + ": error '" + err
                   + "' lacks 'constant max_polls must be >= 1'");
    }

    /* lowerers: seq_cst survives */
    std::string seq_ir;
    err = build("seq_cst", 1000, &seq_ir);
    expect(err.empty(), "seq_cst / 1000 builds: " + err);
    lowered h = lower_hip(seq_ir);
    expect(h.status == ROCKE_OK && has(h.text, "__ATOMIC_SEQ_CST"),
           "HIP keeps seq_cst: " + h.message);
    lowered l = lower_llvm(seq_ir);
    expect(l.status == ROCKE_OK && has(l.text, "seq_cst"), "LLVM keeps seq_cst: " + l.message);

    /* lowerers: an ordering on unverified IR is refused, not weakened / pasted */
    for(const char* ord : {"release", "acq_rel", "relaxed"})
    {
        std::string ir = with_ordering(acquire_ir, ord);
        h = lower_hip(ir);
        expect(h.status != ROCKE_OK && has(h.message, "unknown ordering"),
               std::string("HIP accepted ordering ") + ord + ": " + h.message);
        l = lower_llvm(ir);
        expect(l.status != ROCKE_OK && has(l.message, "unknown ordering"),
               std::string("LLVM accepted ordering ") + ord + ": " + l.message);
    }

    if(failures != 0)
    {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("OK\n");
    return 0;
}
