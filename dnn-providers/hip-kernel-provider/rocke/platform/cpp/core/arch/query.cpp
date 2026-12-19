// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * arch_target_arch_target_query.c -- bucket 1 of the C99 port of
 * rocke.core.arch.target.
 *
 * Implements the query surface: MmaOp getters, MmaCatalog enumeration/lookup,
 * ArchTarget predicates/getters, and the from_gfx / known_arches / arch_from_isa
 * module functions. The frozen SSOT tables + shared helpers live in bucket 0
 * (arch_target_data.c) and are referenced via rocke/arch_target_internal.h.
 */

#include "rocke/unicode_printable.h"
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#include "mma_family_index.h"
#include "rocke/arch_domain.h"
#include "rocke/arch_target.h"
#include "rocke/arch_target_internal.h"
#include "rocke/error.hpp"
#include "rocke/ir.h"

/* ---------------------------------------------------------- local helpers */

/* Raise a genuine query failure as a ckc::Error (mirroring the Python `raise`);
 * the public entry boundary catches it and records status + message on the
 * builder, so the extern "C" ABI is unchanged. This is used ONLY for true
 * errors (the "no verified layout map" NotImplementedError-equivalent). The
 * legitimate "not found" query results in this file return NULL with no error
 * and never route through here. [[noreturn]] keeps the existing
 * `rocke_ati_q_set_err(...); return NULL;` call site valid -- the return is simply
 * never reached. */
[[noreturn]] static void
    rocke_ati_q_set_err(rocke_ir_builder_t* b, rocke_status_t st, const char* fmt, ...)
{
    (void)b;
    char msg[ROCKE_ERR_MSG_CAP];
    va_list ap;
    va_start(ap, fmt);
    (void)vsnprintf(msg, sizeof(msg), fmt, ap);
    va_end(ap);
    msg[sizeof(msg) - 1] = '\0';
    ckc::raise_status(st, msg);
}

/* family argument default ("mma"), matching the Python keyword default. */
static const char* rocke_ati_family_or_default(const char* family)
{
    return family ? family : "mma";
}

static const char* rocke_ati_scale_dtype(const char* dtype)
{
    return dtype && strcmp(dtype, "fp8e4m3") == 0 ? "e4m3" : dtype;
}

static void rocke_ati_validate_scales(const rocke_mma_scale_filter_t* scales)
{
    if(!scales)
        return;
    if(!scales->a_scale_dtype && !scales->b_scale_dtype && scales->scale_block_k == 0)
        return;
    const char* dtypes[2] = {scales->a_scale_dtype, scales->b_scale_dtype};
    for(int i = 0; i < 2; ++i)
    {
        const char* dtype = rocke_ati_scale_dtype(dtypes[i]);
        if(!dtype
           || (strcmp(dtype, "e8m0") != 0 && strcmp(dtype, "e4m3") != 0
               && strcmp(dtype, "e5m3") != 0))
            ckc::raise_status(ROCKE_ERR_VALUE, "MMA scale dtype must be e8m0, e4m3, or e5m3");
    }
    if(scales->scale_block_k != 16 && scales->scale_block_k != 32)
        ckc::raise_status(ROCKE_ERR_VALUE,
                          "MMA scale_block_k must be an integer equal to 16 or 32");
}

static bool rocke_ati_scales_match(const rocke_mma_op_t* op, const rocke_mma_scale_filter_t* scales)
{
    if(!scales)
        return true;
    if(scales->scale_block_k != op->srcs[0].scale_block_size
       || scales->scale_block_k != op->srcs[1].scale_block_size)
        return false;
    const char* actual[2] = {op->srcs[0].scale_dtype, op->srcs[1].scale_dtype};
    const char* queried[2] = {scales->a_scale_dtype, scales->b_scale_dtype};
    for(int i = 0; i < 2; ++i)
    {
        const char* expected = rocke_ati_scale_dtype(queried[i]);
        const char* dtype = rocke_ati_scale_dtype(actual[i]);
        if(bool(expected) != bool(dtype) || (dtype && strcmp(expected, dtype) != 0))
            return false;
    }
    return true;
}

/* ============================== MMA atom getters ====================== */

void rocke_mma_op_shape(const rocke_mma_op_t* op, int* m, int* n, int* k)
{
    if(!op)
    {
        if(m)
            *m = 0;
        if(n)
            *n = 0;
        if(k)
            *k = 0;
        return;
    }
    if(m)
        *m = op->m;
    if(n)
        *n = op->n;
    if(k)
        *k = op->k;
}

const char* rocke_mma_op_dst_dtype(const rocke_mma_op_t* op)
{
    return op ? op->dst.dtype : NULL;
}

/* MmaOp._require_layout: returns the map, or NULL + (on a non-NULL builder)
 * the NotImplementedError-equivalent sticky error with byte-identical text. */
static const rocke_layout_map_t* rocke_ati_require_layout(const rocke_mma_op_t* op,
                                                          const rocke_layout_map_t* layout,
                                                          const char* role,
                                                          rocke_ir_builder_t* b)
{
    if(!op)
        return NULL;
    if(layout != NULL)
        return layout;
    rocke_ati_q_set_err(b,
                        ROCKE_ERR_NOTIMPL,
                        "no verified '%s' layout map for MMA op_id '%s' "
                        "(%dx%dx%d); add one to _MMA_FRAGMENT_INFO before "
                        "consuming it",
                        role,
                        op->op_id ? op->op_id : "",
                        op->m,
                        op->n,
                        op->k);
    return NULL;
}

const rocke_layout_map_t* rocke_mma_op_a_layout(const rocke_mma_op_t* op, rocke_ir_builder_t* b)
{
    return rocke_mma_op_src_layout(op, 0, b);
}

const rocke_layout_map_t* rocke_mma_op_b_layout(const rocke_mma_op_t* op, rocke_ir_builder_t* b)
{
    return rocke_mma_op_src_layout(op, 1, b);
}

const rocke_layout_map_t* rocke_mma_op_c_layout(const rocke_mma_op_t* op, rocke_ir_builder_t* b)
{
    return rocke_mma_op_src_layout(op, 2, b);
}

const rocke_layout_map_t*
    rocke_mma_op_src_layout(const rocke_mma_op_t* op, int index, rocke_ir_builder_t* b)
{
    if(index < 0 || index >= 3)
    {
        rocke_ati_q_set_err(b, ROCKE_ERR_VALUE, "MMA src index %d is outside [0, 3)", index);
    }
    char role[8];
    (void)snprintf(role, sizeof(role), "src%d", index);
    return rocke_ati_require_layout(op, op ? op->srcs[index].layout : NULL, role, b);
}

const rocke_layout_map_t* rocke_mma_op_dst_layout(const rocke_mma_op_t* op, rocke_ir_builder_t* b)
{
    return rocke_ati_require_layout(op, op ? op->dst.layout : NULL, "dst", b);
}

const rocke_layout_map_t*
    rocke_mma_op_src_scale_layout(const rocke_mma_op_t* op, int index, rocke_ir_builder_t* b)
{
    if(index < 0 || index >= 3)
        rocke_ati_q_set_err(b, ROCKE_ERR_VALUE, "MMA src index %d is outside [0, 3)", index);
    char role[16];
    snprintf(role, sizeof(role), "scale_src%d", index);
    return rocke_ati_require_layout(op, op ? op->srcs[index].scale_layout : NULL, role, b);
}
const rocke_layout_map_t* rocke_mma_op_a_scale_layout(const rocke_mma_op_t* op,
                                                      rocke_ir_builder_t* b)
{
    return rocke_mma_op_src_scale_layout(op, 0, b);
}
const rocke_layout_map_t* rocke_mma_op_b_scale_layout(const rocke_mma_op_t* op,
                                                      rocke_ir_builder_t* b)
{
    return rocke_mma_op_src_scale_layout(op, 1, b);
}
const rocke_layout_map_t* rocke_mma_op_acc_layout(const rocke_mma_op_t* op, rocke_ir_builder_t* b)
{
    return rocke_mma_op_src_layout(op, 2, b);
}

/* ============================== MMA catalog =========================== */

const rocke_mma_op_t* rocke_mma_catalog_ops(const rocke_mma_catalog_t* cat, int* num_out)
{
    if(!cat)
    {
        if(num_out)
            *num_out = 0;
        return NULL;
    }
    if(num_out)
        *num_out = cat->num_ops;
    return cat->ops;
}

/* Shared predicate matching MmaCatalog.enumerate's per-op filter. dtypes here
 * are already-normalised canonical keys (a/b/c). family is non-NULL. m/n < 0
 * mean "any" (Python None). */
static bool rocke_ati_op_matches(const rocke_mma_op_t* op,
                                 const char* family,
                                 const char* a,
                                 const char* b,
                                 const char* c,
                                 const char* d,
                                 int m,
                                 int n,
                                 const rocke_mma_scale_filter_t* scales)
{
    if(strcmp(op->family, family) != 0)
        return false;
    if(strcmp(op->srcs[0].dtype, a) != 0)
        return false;
    if(strcmp(op->srcs[1].dtype, b) != 0)
        return false;
    if(strcmp(op->srcs[2].dtype, c) != 0)
        return false;
    if(strcmp(op->dst.dtype, d) != 0)
        return false;
    if(m >= 0 && op->m != m)
        return false;
    if(n >= 0 && op->n != n)
        return false;
    return rocke_ati_scales_match(op, scales);
}

/* Mirrors target._prefer_native: an emulated atom is dropped when a native atom
 * of the same shape also satisfies the query, because the native one is always
 * the better choice -- fewer instructions, no less accurate. The shape test is
 * per-atom rather than catalog-wide so an emulated shape with no native
 * counterpart survives.
 *
 * A native atom short-circuits, so a catalog with no emulated rows -- every
 * catalog predating XF32 -- never reaches the scan and selection is unchanged. */
static bool rocke_ati_op_shadowed_by_native(const rocke_mma_catalog_t* cat,
                                            const rocke_mma_op_t* op,
                                            const char* family,
                                            const char* a,
                                            const char* b,
                                            const char* c,
                                            const char* d,
                                            int m,
                                            int n,
                                            const rocke_mma_scale_filter_t* scales)
{
    int i;
    if(rocke_arch_mma_op_is_native(op))
        return false;
    for(i = 0; i < cat->num_ops; ++i)
    {
        const rocke_mma_op_t* other = &cat->ops[i];
        if(!rocke_arch_mma_op_is_native(other))
            continue;
        if(other->m != op->m || other->n != op->n || other->k != op->k)
            continue;
        if(rocke_ati_op_matches(other, family, a, b, c, d, m, n, scales))
            return true;
    }
    return false;
}

/* The single predicate every selection entry point filters on: matches the
 * query AND is not shadowed by a native atom. Keeping the two joined here is
 * what stops one entry point from forgetting the preference rule. */
static bool rocke_ati_op_selectable(const rocke_mma_catalog_t* cat,
                                    const rocke_mma_op_t* op,
                                    const char* family,
                                    const char* a,
                                    const char* b,
                                    const char* c,
                                    const char* d,
                                    int m,
                                    int n,
                                    const rocke_mma_scale_filter_t* scales)
{
    return rocke_ati_op_matches(op, family, a, b, c, d, m, n, scales)
           && !rocke_ati_op_shadowed_by_native(cat, op, family, a, b, c, d, m, n, scales);
}

static const char* rocke_ati_require_indexed_dtypes(const char* const src_dtypes[3],
                                                    const char* dst_dtype)
{
    if(!src_dtypes || !src_dtypes[0] || !src_dtypes[1] || !src_dtypes[2])
        ckc::raise_status(ROCKE_ERR_VALUE, "indexed MMA query requires three source dtypes");
    return dst_dtype ? dst_dtype : src_dtypes[2];
}

int rocke_mma_catalog_enumerate_indexed(const rocke_mma_catalog_t* cat,
                                        const char* family,
                                        const char* const src_dtypes[3],
                                        const char* dst_dtype,
                                        int m,
                                        int n,
                                        const rocke_mma_op_t** out,
                                        int cap,
                                        const rocke_mma_scale_filter_t* scales)
{
    char abuf[64], bbuf[64], cbuf[64], dbuf[64];
    const char *a, *bd, *c, *d, *fam;
    int i, total = 0;

    if(!cat)
        return 0;
    dst_dtype = rocke_ati_require_indexed_dtypes(src_dtypes, dst_dtype);
    rocke_ati_validate_scales(scales);
    fam = rocke_ati_family_or_default(family);
    a = rocke_normalize_dtype(src_dtypes[0], abuf, sizeof abuf);
    bd = rocke_normalize_dtype(src_dtypes[1], bbuf, sizeof bbuf);
    c = rocke_normalize_dtype(src_dtypes[2], cbuf, sizeof cbuf);
    d = rocke_normalize_dtype(dst_dtype, dbuf, sizeof dbuf);

    for(i = 0; i < cat->num_ops; ++i)
    {
        const rocke_mma_op_t* op = &cat->ops[i];
        if(!rocke_ati_op_selectable(cat, op, fam, a, bd, c, d, m, n, scales))
            continue;
        if(out && total < cap)
            out[total] = op;
        ++total;
    }
    return total;
}

int rocke_mma_catalog_enumerate(const rocke_mma_catalog_t* cat,
                                const char* family,
                                const char* a_dtype,
                                const char* b_dtype,
                                const char* c_dtype,
                                int m,
                                int n,
                                const rocke_mma_op_t** out,
                                int cap,
                                const rocke_mma_scale_filter_t* scales,
                                const char* dst_dtype)
{
    const char* src_dtypes[3] = {a_dtype, b_dtype, c_dtype};
    return rocke_mma_catalog_enumerate_indexed(
        cat, family, src_dtypes, dst_dtype, m, n, out, cap, scales);
}

bool rocke_mma_catalog_has_shape_indexed(const rocke_mma_catalog_t* cat,
                                         const char* family,
                                         const char* const src_dtypes[3],
                                         const char* dst_dtype,
                                         int m,
                                         int n,
                                         int k,
                                         const rocke_mma_scale_filter_t* scales)
{
    char abuf[64], bbuf[64], cbuf[64], dbuf[64];
    const char *a, *bd, *c, *d, *fam;
    int i;

    if(!cat)
        return false;
    dst_dtype = rocke_ati_require_indexed_dtypes(src_dtypes, dst_dtype);
    rocke_ati_validate_scales(scales);
    fam = rocke_ati_family_or_default(family);
    a = rocke_normalize_dtype(src_dtypes[0], abuf, sizeof abuf);
    bd = rocke_normalize_dtype(src_dtypes[1], bbuf, sizeof bbuf);
    c = rocke_normalize_dtype(src_dtypes[2], cbuf, sizeof cbuf);
    d = rocke_normalize_dtype(dst_dtype, dbuf, sizeof dbuf);

    /* Python enumerates with m=m, n=n then checks op.shape == (m, n, k). */
    for(i = 0; i < cat->num_ops; ++i)
    {
        const rocke_mma_op_t* op = &cat->ops[i];
        if(!rocke_ati_op_selectable(cat, op, fam, a, bd, c, d, m, n, scales))
            continue;
        if(op->m == m && op->n == n && op->k == k)
            return true;
    }
    return false;
}

bool rocke_mma_catalog_has_shape(const rocke_mma_catalog_t* cat,
                                 const char* family,
                                 const char* a_dtype,
                                 const char* b_dtype,
                                 const char* c_dtype,
                                 int m,
                                 int n,
                                 int k,
                                 const rocke_mma_scale_filter_t* scales,
                                 const char* dst_dtype)
{
    const char* src_dtypes[3] = {a_dtype, b_dtype, c_dtype};
    return rocke_mma_catalog_has_shape_indexed(cat, family, src_dtypes, dst_dtype, m, n, k, scales);
}

const rocke_mma_op_t*
    rocke_mma_catalog_select_largest_k_indexed(const rocke_mma_catalog_t* cat,
                                               const char* family,
                                               const char* const src_dtypes[3],
                                               const char* dst_dtype,
                                               int m,
                                               int n,
                                               int k_max,
                                               const rocke_mma_scale_filter_t* scales)
{
    char abuf[64], bbuf[64], cbuf[64], dbuf[64];
    const char *a, *bd, *c, *d, *fam;
    const rocke_mma_op_t* best = NULL;
    int i;
    bool ambiguous = false;

    if(!cat)
        return NULL;
    dst_dtype = rocke_ati_require_indexed_dtypes(src_dtypes, dst_dtype);
    rocke_ati_validate_scales(scales);
    fam = rocke_ati_family_or_default(family);
    a = rocke_normalize_dtype(src_dtypes[0], abuf, sizeof abuf);
    bd = rocke_normalize_dtype(src_dtypes[1], bbuf, sizeof bbuf);
    c = rocke_normalize_dtype(src_dtypes[2], cbuf, sizeof cbuf);
    d = rocke_normalize_dtype(dst_dtype, dbuf, sizeof dbuf);

    for(i = 0; i < cat->num_ops; ++i)
    {
        const rocke_mma_op_t* op = &cat->ops[i];
        if(!rocke_ati_op_selectable(cat, op, fam, a, bd, c, d, m, n, scales))
            continue;
        if(k_max >= 0 && op->k > k_max)
            continue; /* Python: k_max is None || op.k <= k_max */
        if(best == NULL || op->k > best->k)
        {
            best = op;
            ambiguous = false;
        }
        else if(op->k == best->k)
            ambiguous = true;
    }
    if(ambiguous)
        ckc::raise_status(ROCKE_ERR_VALUE,
                          "ambiguous MMA query; specify the full operand contract");
    return best;
}

const rocke_mma_op_t* rocke_mma_catalog_select_largest_k(const rocke_mma_catalog_t* cat,
                                                         const char* family,
                                                         const char* a_dtype,
                                                         const char* b_dtype,
                                                         const char* c_dtype,
                                                         int m,
                                                         int n,
                                                         int k_max,
                                                         const rocke_mma_scale_filter_t* scales,
                                                         const char* dst_dtype)
{
    const char* src_dtypes[3] = {a_dtype, b_dtype, c_dtype};
    return rocke_mma_catalog_select_largest_k_indexed(
        cat, family, src_dtypes, dst_dtype, m, n, k_max, scales);
}

const rocke_mma_op_t* rocke_mma_catalog_by_op_id(const rocke_mma_catalog_t* cat, const char* op_id)
{
    int i;
    if(!cat || !op_id)
        return NULL;
    for(i = 0; i < cat->num_ops; ++i)
    {
        const rocke_mma_op_t* op = &cat->ops[i];
        if(op->op_id && strcmp(op->op_id, op_id) == 0)
            return op;
    }
    return NULL;
}

const rocke_mma_op_t* rocke_mma_catalog_op_for_shape_indexed(const rocke_mma_catalog_t* cat,
                                                             const char* family,
                                                             const char* const src_dtypes[3],
                                                             const char* dst_dtype,
                                                             int m,
                                                             int n,
                                                             int k,
                                                             const rocke_mma_scale_filter_t* scales)
{
    char abuf[64], bbuf[64], cbuf[64], dbuf[64];
    const char *a, *bd, *c, *d, *fam;
    int i;
    const rocke_mma_op_t* match = NULL;

    if(!cat)
        return NULL;
    dst_dtype = rocke_ati_require_indexed_dtypes(src_dtypes, dst_dtype);
    rocke_ati_validate_scales(scales);
    fam = rocke_ati_family_or_default(family);
    a = rocke_normalize_dtype(src_dtypes[0], abuf, sizeof abuf);
    bd = rocke_normalize_dtype(src_dtypes[1], bbuf, sizeof bbuf);
    c = rocke_normalize_dtype(src_dtypes[2], cbuf, sizeof cbuf);
    d = rocke_normalize_dtype(dst_dtype, dbuf, sizeof dbuf);

    /* Exact selection requires a unique operand contract. */
    for(i = 0; i < cat->num_ops; ++i)
    {
        const rocke_mma_op_t* op = &cat->ops[i];
        if(!rocke_ati_op_selectable(cat, op, fam, a, bd, c, d, m, n, scales))
            continue;
        if(op->k == k)
        {
            if(match)
                ckc::raise_status(ROCKE_ERR_VALUE,
                                  "ambiguous MMA query; specify the full operand contract");
            match = op;
        }
    }
    return match;
}

const rocke_mma_op_t* rocke_mma_catalog_op_for_shape(const rocke_mma_catalog_t* cat,
                                                     const char* family,
                                                     const char* a_dtype,
                                                     const char* b_dtype,
                                                     const char* c_dtype,
                                                     int m,
                                                     int n,
                                                     int k,
                                                     const rocke_mma_scale_filter_t* scales,
                                                     const char* dst_dtype)
{
    const char* src_dtypes[3] = {a_dtype, b_dtype, c_dtype};
    return rocke_mma_catalog_op_for_shape_indexed(
        cat, family, src_dtypes, dst_dtype, m, n, k, scales);
}

/* ===================== bare-op_id SSOT lookups ======================== */

const char* rocke_arch_mma_op_id_family(const char* op_id)
{
    if(!op_id)
        return NULL;
    // Function-local static initialization publishes the immutable index once,
    // including when independent builders first query it concurrently.
    static const rocke_ati_mma_family_index index(rocke_ati_arch_registry,
                                                  rocke_ati_arch_registry_len);
    return index.lookup(op_id);
}

const rocke_mma_op_t* rocke_arch_mma_op_by_id(const char* op_id)
{
    if(!op_id)
        return NULL;
    /* Mirrors target._mma_op_by_id: the registry is in known-arch order. */
    for(int i = 0; i < rocke_ati_arch_registry_len; ++i)
    {
        const rocke_arch_target_t* t = rocke_ati_arch_registry[i].target;
        const rocke_mma_op_t* op = t ? rocke_mma_catalog_by_op_id(&t->mma, op_id) : NULL;
        if(op)
            return op;
    }
    return NULL;
}

const char* rocke_arch_mma_op_id_dst_dtype(const char* op_id)
{
    int i;
    if(!op_id)
    {
        return NULL;
    }
    /* Mirrors target._op_id_dst_dtype()[op_id]: the dst dtype names a
     * specific atom, so it is invariant across the arches that list op_id --
     * the first catalog hit wins. The catalog dst.dtype is already the normalised
     * (canonical) key, matching normalize_dtype(o["dst"]["dtype"]). Op_ids absent from
     * every catalog return NULL. */
    for(i = 0; i < rocke_ati_arch_registry_len; ++i)
    {
        const rocke_arch_target_t* t = rocke_ati_arch_registry[i].target;
        const rocke_mma_op_t* op = t ? rocke_mma_catalog_by_op_id(&t->mma, op_id) : NULL;
        if(op)
        {
            return op->dst.dtype;
        }
    }
    return NULL;
}

const char* rocke_arch_mma_op_id_c_dtype(const char* op_id)
{
    const rocke_mma_op_t* op = rocke_arch_mma_op_by_id(op_id);
    return op ? op->srcs[2].dtype : NULL;
}

bool rocke_arch_mma_op_is_native(const rocke_mma_op_t* op)
{
    /* Mirrors MmaOp.is_native. A NULL op is native by the same reasoning the
     * header gives: there is no expansion for a row we do not have. */
    if(!op)
    {
        return true;
    }
    return op->emulation_recipe == ROCKE_MMA_EMULATION_NONE;
}

const char* rocke_arch_mma_op_physical_op_id(const rocke_mma_op_t* op)
{
    /* Mirrors MmaOp.emulation.physical_op_id, with "native" folded into the
     * same NULL answer: either way there is no other instruction to issue. */
    if(rocke_arch_mma_op_is_native(op))
    {
        return NULL;
    }
    return op->emulation_physical_op_id;
}

bool rocke_arch_mma_op_id_emulated_operands(const char* op_id, int* a_len, int* b_len, int* c_len)
{
    int i;
    if(!op_id)
    {
        return false;
    }
    /* Mirrors target._op_id_emulated_tf32_operands()[op_id]. Python derives the
     * lengths from the physical atom; this static table restates them on the
     * row, pinned equal by tests/core/test_mma_catalog_lookup.cpp, so reading
     * the row is the same answer. */
    for(i = 0; i < rocke_ati_arch_registry_len; ++i)
    {
        const rocke_arch_target_t* t = rocke_ati_arch_registry[i].target;
        const rocke_mma_op_t* op = t ? rocke_mma_catalog_by_op_id(&t->mma, op_id) : NULL;
        if(op && !rocke_arch_mma_op_is_native(op) && op->srcs[0].dtype && op->srcs[1].dtype
           && strcmp(op->srcs[0].dtype, "tf32") == 0 && strcmp(op->srcs[1].dtype, "tf32") == 0)
        {
            if(a_len)
            {
                *a_len = op->srcs[0].frag_len;
            }
            if(b_len)
            {
                *b_len = op->srcs[1].frag_len;
            }
            if(c_len)
            {
                *c_len = op->srcs[2].frag_len;
            }
            return true;
        }
    }
    return false;
}

const char* rocke_arch_mma_op_id_physical_op_id(const char* op_id)
{
    int i;
    if(!op_id)
    {
        return NULL;
    }
    /* The bare-op_id twin of rocke_arch_mma_op_physical_op_id, mirroring
     * target._op_id_physical_op_id()[op_id]: the first catalog row that emulates
     * op_id wins, and a natively-encoded row contributes nothing, so the scan
     * goes on past one. Op_ids no catalog emulates return NULL. */
    for(i = 0; i < rocke_ati_arch_registry_len; ++i)
    {
        const rocke_arch_target_t* t = rocke_ati_arch_registry[i].target;
        const rocke_mma_op_t* op = t ? rocke_mma_catalog_by_op_id(&t->mma, op_id) : NULL;
        const char* physical = rocke_arch_mma_op_physical_op_id(op);
        if(physical)
        {
            return physical;
        }
    }
    return NULL;
}

/* ============================== arch target =========================== */

const rocke_arch_target_t* rocke_arch_target_from_gfx(const char* gfx)
{
    int i;
    if(!gfx)
        return NULL;
    /* Mirrors ArchTarget.from_gfx -> _build_target (lru_cache singletons): the
     * registry rows already hold fully-built descriptors. */
    for(i = 0; i < rocke_ati_arch_registry_len; ++i)
    {
        const rocke_ati_arch_row_t* row = &rocke_ati_arch_registry[i];
        if(row->gfx && strcmp(row->gfx, gfx) == 0)
            return row->target;
    }
    return NULL; /* Python raises KeyError; here NULL is the failure sentinel. */
}

const char* rocke_arch_isa_triple(const rocke_arch_target_t* t, char* out, size_t out_cap)
{
    int n;
    if(!t || !out || out_cap == 0)
        return NULL;
    n = snprintf(out, out_cap, "amdgcn-amd-amdhsa--%s", t->gfx ? t->gfx : "");
    if(n < 0 || (size_t)n >= out_cap)
        return NULL; /* truncated / too small */
    return out;
}

bool rocke_arch_fits_lds(const rocke_arch_target_t* t, long bytes_in_use)
{
    if(!t)
        return false;
    return bytes_in_use <= (long)t->lds_capacity_bytes;
}

bool rocke_arch_supports_dtype_combo_indexed(const rocke_arch_target_t* t,
                                             const char* const src_dtypes[3],
                                             const char* dst_dtype,
                                             const char* family)
{
    if(!t)
        return false;
    /* Python: len(enumerate(...)) > 0 (m/n omitted => None => "any"). */
    return rocke_mma_catalog_enumerate_indexed(
               &t->mma, family, src_dtypes, dst_dtype, -1, -1, NULL, 0)
           > 0;
}

bool rocke_arch_supports_dtype_combo(
    const rocke_arch_target_t* t, const char* a, const char* b, const char* c, const char* family)
{
    const char* src_dtypes[3] = {a, b, c};
    return rocke_arch_supports_dtype_combo_indexed(t, src_dtypes, c, family);
}

int rocke_arch_max_vector_load_dwords(const rocke_arch_target_t* t, const char* dtype)
{
    (void)dtype; /* gated by the buffer-load path, not the element type today. */
    if(!t)
        return 0;
    return t->memory.buffer_load_max_dwords;
}

int rocke_arch_async_lds_max_dwords(const rocke_arch_target_t* t)
{
    /* Python: ArchTarget.async_lds_max_dwords. Every buffer_load_lds emitter
     * must clamp to this -- the backend does not diagnose an over-wide one,
     * it aborts the whole process. */
    if(!t)
        return 0;
    return t->memory.async_lds_max_dwords;
}

const int rocke_lds_dma_encoded_dwords[ROCKE_LDS_DMA_ENCODED_DWORDS_N] = {1, 3, 4};

int rocke_arch_async_lds_dwords(const rocke_arch_target_t* t,
                                int out[ROCKE_LDS_DMA_ENCODED_DWORDS_N])
{
    /* Python: ArchTarget.async_lds_dwords. */
    int n = 0;
    if(!t || !t->memory.has_async_lds)
        return 0;
    for(int i = 0; i < ROCKE_LDS_DMA_ENCODED_DWORDS_N; ++i)
        if(rocke_lds_dma_encoded_dwords[i] <= t->memory.async_lds_max_dwords)
            out[n++] = rocke_lds_dma_encoded_dwords[i];
    return n;
}

int rocke_arch_max_threads_per_block(const rocke_arch_target_t* t)
{
    if(!t)
        return 0;
    return t->limits.max_threads_per_block;
}

bool rocke_arch_has_dpp_row_xmask(const rocke_arch_target_t* t)
{
    /* Python: ArchTarget.has_dpp_row_xmask. An allow-list of the gfx10+
     * families; the gfx9 CDNA families (gfx9_mfma, gfx950) and any family not
     * listed get the base-DPP encodings. */
    if(!t || !t->target_family)
        return false;
    return strcmp(t->target_family, "gfx11_rdna") == 0
           || strcmp(t->target_family, "gfx12_rdna") == 0
           || strcmp(t->target_family, "gfx12_cdna") == 0;
}

/* ============================== module fns ============================ */

const char* const* rocke_known_arches(int* count)
{
    /* Python: tuple(sorted(_load_specs())). Bucket 0 keeps rocke_ati_known_arches
     * sorted + NULL-terminated alongside the registry. */
    if(count)
        *count = rocke_ati_arch_registry_len;
    return rocke_ati_known_arches;
}

/* Copy `text` into out at `pos`, as much as fits in out_cap with its NUL, and
 * return strlen(text): the amount pos advances whether or not it fitted. */
static size_t append_at(char* out, size_t out_cap, size_t pos, const char* text)
{
    const size_t length = strlen(text);
    size_t copied;

    if(out != NULL && pos < out_cap)
    {
        copied = length < out_cap - pos - 1 ? length : out_cap - pos - 1;
        memcpy(out + pos, text, copied);
        out[pos + copied] = '\0';
    }
    return length;
}

/* Python repr(list) over rocke_known_arches(): "['gfx908', 'gfx90a']". */
size_t rocke_known_arch_list_repr(char* out, size_t out_cap, bool (*keep)(const char* gfx))
{
    int count = 0;
    const char* const* arches = rocke_known_arches(&count);
    size_t pos = 0;
    bool first = true;
    int i;

    pos += append_at(out, out_cap, pos, "[");
    for(i = 0; i < count; ++i)
    {
        if(keep != NULL && !keep(arches[i]))
        {
            continue;
        }
        pos += append_at(out, out_cap, pos, first ? "'" : ", '");
        pos += append_at(out, out_cap, pos, arches[i]);
        pos += append_at(out, out_cap, pos, "'");
        first = false;
    }
    pos += append_at(out, out_cap, pos, "]");
    return pos;
}

/* Reproduce str(KeyError(_build_target message)) for an unknown gfx target:
 *
 *   Python _build_target: raise KeyError(
 *     f"unknown gfx target {gfx!r}; known: {sorted(specs)}. "
 *     f"Add a row to {_DATA_FILE.name}.")
 *
 * str(KeyError(msg)) == repr(msg), so the text is two reprs deep: repr(gfx)
 * inside the message, then repr of the whole message. Both follow CPython's
 * str.repr: quote with ' unless the text holds ' and no " (then "), escape the
 * chosen quote, backslash, \n \r \t, and every other non-printable character
 * as \xNN, \uNNNN or \UNNNNNNNN (CPython's str.isprintable() is the test; the
 * table is include/rocke/unicode_nonprintable.inc, generated for one Unicode
 * version, 15.0 for CPython 3.12). Bytes that are not valid UTF-8 pass through.
 * The message always
 * holds ' (the arch list), so the outer quote is " unless the message also
 * holds a " (gfx holds one, or repr(gfx) is " quoted).
 * The text is truncated to out_cap (always terminated); a NULL gfx is None.
 * sorted(specs) renders as ['gfx...', 'gfx...']. */
namespace
{
struct reason_sink
{
    char* out;
    size_t cap;
    size_t pos;
    void put(char c)
    {
        if(pos + 1 < cap)
            out[pos] = c;
        ++pos;
    }
    void put(const char* s)
    {
        for(; *s != '\0'; ++s)
            put(*s);
    }
};

/* The message bytes, escaped as the outer repr does (quote `q`). */
void put_outer(reason_sink& sink, char q, unsigned char c)
{
    static const char hex[] = "0123456789abcdef";
    if(c == '\\' || c == (unsigned char)q)
    {
        sink.put('\\');
        sink.put((char)c);
    }
    else if(c == '\n')
        sink.put("\\n");
    else if(c == '\r')
        sink.put("\\r");
    else if(c == '\t')
        sink.put("\\t");
    else if(c < 0x20 || c == 0x7f)
    {
        sink.put("\\x");
        sink.put(hex[c >> 4]);
        sink.put(hex[c & 15]);
    }
    else
        sink.put((char)c);
}

void put_outer(reason_sink& sink, char q, const char* s)
{
    for(; *s != '\0'; ++s)
        put_outer(sink, q, (unsigned char)*s);
}

} // namespace

/* The buffer size that holds the text of rocke_set_unknown_arch_reason(gfx)
 * whole: every byte becomes at most 5 characters (a non-printable 4-byte
 * code point is \UXXXXXXXX, 10, doubled backslash 11, per 4 bytes) plus the
 * fixed text and the arch list. */
size_t rocke_unknown_arch_reason_cap(const char* gfx)
{
    return (gfx != NULL ? strlen(gfx) : 4) * 8 + 8192;
}

void rocke_set_unknown_arch_reason(char* out, size_t out_cap, const char* gfx)
{
    if(out == NULL || out_cap == 0)
    {
        return;
    }
    static const char hex[] = "0123456789abcdef";
    reason_sink sink{out, out_cap, 0};
    const char* text = gfx != NULL ? gfx : "None";
    const bool has_single = strchr(text, '\'') != NULL;
    const bool has_double = strchr(text, '"') != NULL;
    /* The inner quote of repr(gfx). */
    const char inner = (has_single && !has_double) ? '"' : '\'';
    /* The outer quote: the message holds ' always, and " when gfx holds one or
     * repr(gfx) is " quoted. */
    const char outer = (has_double || inner == '"') ? '\'' : '"';

    sink.put(outer);
    put_outer(sink, outer, "unknown gfx target ");
    if(gfx == NULL)
        put_outer(sink, outer, "None");
    else
    {
        put_outer(sink, outer, (unsigned char)inner);
        for(const unsigned char* p = (const unsigned char*)gfx; *p != '\0';)
        {
            const unsigned char c = *p;
            if(c == '\\' || c == (unsigned char)inner)
            {
                put_outer(sink, outer, (unsigned char)'\\');
                put_outer(sink, outer, c);
                ++p;
            }
            else if(c == '\n')
            {
                put_outer(sink, outer, "\\n");
                ++p;
            }
            else if(c == '\r')
            {
                put_outer(sink, outer, "\\r");
                ++p;
            }
            else if(c == '\t')
            {
                put_outer(sink, outer, "\\t");
                ++p;
            }
            else
            {
                size_t len = 1;
                const uint32_t cp = rocke_unicode::utf8_decode(p, &len);
                if(cp != 0xffffffffu && !rocke_unicode::is_printable(cp))
                {
                    /* repr: \xNN below 0x100, \uNNNN below 0x10000, else \UNNNNNNNN */
                    const int digits = cp < 0x100 ? 2 : cp < 0x10000 ? 4 : 8;
                    put_outer(sink, outer, cp < 0x100 ? "\\x" : cp < 0x10000 ? "\\u" : "\\U");
                    for(int sh = (digits - 1) * 4; sh >= 0; sh -= 4)
                        put_outer(sink, outer, (unsigned char)hex[(cp >> sh) & 15]);
                }
                else
                {
                    for(size_t k = 0; k < len; ++k)
                        put_outer(sink, outer, p[k]);
                }
                p += len;
            }
        }
        put_outer(sink, outer, (unsigned char)inner);
    }
    put_outer(sink, outer, "; known: ");
    /* The arch list, ' quoted (escaped as the outer quote requires). */
    int count = 0;
    const char* const* arches = rocke_known_arches(&count);
    put_outer(sink, outer, "[");
    for(int i = 0; i < count; ++i)
    {
        put_outer(sink, outer, i == 0 ? "'" : ", '");
        put_outer(sink, outer, arches[i]);
        put_outer(sink, outer, "'");
    }
    put_outer(sink, outer, "]");
    put_outer(sink, outer, ". Add a row to arch_specs.json.");
    sink.put(outer);
    out[sink.pos < out_cap ? sink.pos : out_cap - 1] = '\0';
}

/* Return the final gfx component without discarding profile or feature suffixes. */
static const char* rocke_target_id_start(const char* isa)
{
    const char* target = isa;
    const char* next = isa;
    while((next = strstr(next, "gfx")) != NULL)
    {
        target = next;
        next += 3;
    }
    return target;
}

/* LLVM defines generic-processor membership explicitly; it is not a naming
 * wildcard. Membership comes from rocke_ati_generic_targets (arch_specs.json
 * "generic_targets"), aligned with LLVM's AMDGPU Generic Processors table:
 * https://llvm.org/docs/AMDGPUUsage.html#amdgpu-generic-processor-table
 * A member without its own catalog row uses its generic row; every member of a
 * catalogued generic target has a row of its own, so this serves only names
 * the catalog does not list. */
static const char* rocke_generic_arch_alias(const char* target_id)
{
    size_t name_len = strcspn(target_id, ":");
    for(int i = 0; i < rocke_ati_arch_registry_len; ++i)
    {
        const char* arch = rocke_ati_known_arches[i];
        size_t len = strlen(arch);
        if(len <= name_len && strncmp(target_id, arch, len) == 0
           && (len == name_len || target_id[len] == '-'))
            return NULL;
    }
    for(const rocke_ati_generic_row_t* row = rocke_ati_generic_targets; row->generic != NULL; ++row)
    {
        for(const char* const* member = row->members; *member != NULL; ++member)
        {
            size_t len = strlen(*member);
            if(len <= name_len && strncmp(target_id, *member, len) == 0
               && (len == name_len || target_id[len] == '-'))
                return row->generic;
        }
    }
    return NULL;
}

static bool rocke_is_lower_alnum(char c)
{
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z');
}

/* Length of the processor at the start of target_id (Python:
 * processor_from_target_id). A catalog name is kept whole, so names such as
 * gfx11-generic are preserved before removing profile suffixes; otherwise the
 * leading gfx token. Python also tries the generic-target members before the
 * token; every member is a gfx token, so both give the same length. Generic
 * aliases are handled separately because their catalog names are not prefixes
 * of the concrete processor names. */
static size_t rocke_processor_length(const char* target_id)
{
    size_t name_len = strcspn(target_id, ":");
    size_t best = 0;
    int i;
    for(i = 0; i < rocke_ati_arch_registry_len; ++i)
    {
        const char* arch = rocke_ati_known_arches[i];
        size_t len = strlen(arch);
        if(len <= name_len && strncmp(target_id, arch, len) == 0)
        {
            if(len == name_len)
                return len;
            if(target_id[len] == '-' && len > best)
                best = len;
        }
    }
    if(best != 0)
        return best;
    /* Python's fallback is ^(gfx[0-9a-z]+), with ASCII character semantics. */
    if(name_len > 3 && strncmp(target_id, "gfx", 3) == 0)
    {
        size_t len = 3;
        while(len < name_len && rocke_is_lower_alnum(target_id[len]))
            ++len;
        if(len > 3)
            return len;
    }
    return name_len;
}

static const char* rocke_copy_target(const char* target, size_t len, char* out, size_t out_cap)
{
    if(len >= out_cap)
        len = out_cap - 1;
    memcpy(out, target, len);
    out[len] = '\0';
    return out;
}

const char* rocke_target_id_from_isa(const char* isa, char* out, size_t out_cap)
{
    if(!isa || !out || out_cap == 0)
        return NULL;
    const char* target = rocke_target_id_start(isa);
    return rocke_copy_target(target, strlen(target), out, out_cap);
}

/* Format into message unless it is NULL or message_cap is 0. */
static void rocke_set_message(char* message, size_t message_cap, const char* fmt, ...)
{
    if(message == NULL || message_cap == 0)
        return;
    va_list args;
    va_start(args, fmt);
    vsnprintf(message, message_cap, fmt, args);
    va_end(args);
}

/* End of an AMDHSA triple's architecture field at the start of value, else
 * NULL: "amdgcn", or "amdgpu" then digits, then optionally "." and lower-case
 * letters and digits (amdgpu9.42, amdgpu9.0a, amdgpu11). Python: the
 * amdgcn|amdgpu... alternation in the _TARGET_ID pattern in
 * rocke.core.arch.target. */
static const char* rocke_triple_arch_end(const char* value)
{
    if(strncmp(value, "amdgcn", 6) == 0)
        return value + 6;
    if(strncmp(value, "amdgpu", 6) != 0)
        return NULL;
    const char* p = value + 6;
    if(*p < '0' || *p > '9')
        return NULL;
    while(*p >= '0' && *p <= '9')
        ++p;
    if(*p == '.')
    {
        ++p;
        if(!rocke_is_lower_alnum(*p))
            return NULL;
        while(rocke_is_lower_alnum(*p))
            ++p;
    }
    return p;
}

/* Start of the target ID when the whole of value has the form parse_target_id
 * accepts, else NULL. Python: the _TARGET_ID pattern in rocke.core.arch.target. */
static const char* rocke_strict_target_id_start(const char* value)
{
    static const char vendor_os[] = "-amd-amdhsa-";
    static const char unknown_env[] = "unknown-";
    const char* p = value;
    const char* arch_end = rocke_triple_arch_end(p);
    if(arch_end && strncmp(arch_end, vendor_os, sizeof(vendor_os) - 1) == 0)
    {
        p = arch_end + sizeof(vendor_os) - 1;
        if(strncmp(p, unknown_env, sizeof(unknown_env) - 1) == 0)
            p += sizeof(unknown_env) - 1;
        else if(*p == '-')
            ++p;
        else
            return NULL;
    }
    const char* start = p;
    if(strncmp(p, "gfx", 3) != 0)
        return NULL;
    p += 3;
    if(!rocke_is_lower_alnum(*p))
        return NULL;
    while(rocke_is_lower_alnum(*p))
        ++p;
    while(*p == '-')
    {
        ++p;
        if(!rocke_is_lower_alnum(*p))
            return NULL;
        while(rocke_is_lower_alnum(*p))
            ++p;
    }
    while(*p == ':')
    {
        ++p;
        if(!rocke_is_lower_alnum(*p) && *p != '_')
            return NULL;
        while(rocke_is_lower_alnum(*p) || *p == '_')
            ++p;
        if(*p != '+' && *p != '-')
            return NULL;
        ++p;
    }
    return *p == '\0' ? start : NULL;
}

const char*
    rocke_parse_target_id(const char* value, char* out, size_t out_cap, char* err, size_t err_cap)
{
    if(!value || !out || out_cap == 0)
        return NULL;
    const char* target = rocke_strict_target_id_start(value);
    if(target)
        return rocke_copy_target(target, strlen(target), out, out_cap);
    rocke_set_message(err,
                      err_cap,
                      "'%s' is not a target ID: expected an optional amdgcn-amd-amdhsa-- or "
                      "amdgcn-amd-amdhsa-unknown- prefix (or the same with amdgpu and a "
                      "version, such as amdgpu9.42, in place of amdgcn), a processor such as "
                      "gfx942 or gfx11-generic, then any :feature+ or :feature- suffixes",
                      value);
    return NULL;
}

const char* rocke_processor_from_target_id(const char* target_id, char* out, size_t out_cap)
{
    if(!target_id || !out || out_cap == 0)
        return NULL;
    return rocke_copy_target(target_id, rocke_processor_length(target_id), out, out_cap);
}

const char* rocke_base_arch_from_target_id(const char* target_id, char* out, size_t out_cap)
{
    if(!target_id || !out || out_cap == 0)
        return NULL;
    const char* alias = rocke_generic_arch_alias(target_id);
    if(alias)
        return rocke_copy_target(alias, strlen(alias), out, out_cap);
    return rocke_copy_target(target_id, rocke_processor_length(target_id), out, out_cap);
}

/* The generic target the row named by the first len bytes of gfx points at
 * (arch_specs.json "facts_of"), or NULL. */
static const char* rocke_row_facts_of(const char* gfx, size_t len)
{
    for(int i = 0; i < rocke_ati_arch_registry_len; ++i)
    {
        const rocke_ati_arch_row_t* row = &rocke_ati_arch_registry[i];
        if(strlen(row->gfx) == len && strncmp(row->gfx, gfx, len) == 0)
            return row->facts_of;
    }
    return NULL;
}

const char* rocke_arch_facts_of(const char* gfx)
{
    return gfx != NULL ? rocke_row_facts_of(gfx, strlen(gfx)) : NULL;
}

const rocke_ati_gemm_caps_t* rocke_ati_gemm_caps(const rocke_arch_target_t* t)
{
    static const rocke_ati_gemm_caps_t k_none = {};
    if(t == NULL || t->gfx == NULL)
        return &k_none;
    const char* source = rocke_arch_facts_of(t->gfx);
    const char* gfx = source != NULL ? source : t->gfx;
    for(int i = 0; i < rocke_ati_arch_registry_len; ++i)
    {
        const rocke_ati_arch_row_t* row = &rocke_ati_arch_registry[i];
        if(strcmp(row->gfx, gfx) == 0)
            return row->gemm != NULL ? row->gemm : &k_none;
    }
    return &k_none;
}

/* Length of the processor part of target_id with any profile removed
 * (gfx1250-strict:xnack- -> 7); its features start at strcspn(target_id, ":"). */
static size_t rocke_compiler_processor_length(const char* target_id)
{
    size_t name_len = strcspn(target_id, ":");
    size_t base_len = rocke_processor_length(target_id);
    if(base_len < name_len && target_id[base_len] == '-')
        name_len = base_len;
    return name_len;
}

/* Write the first name_len bytes of name followed by features into out. */
static const char* rocke_write_compiler_target(
    const char* name, size_t name_len, const char* features, char* out, size_t out_cap)
{
    if(name_len >= out_cap)
        return rocke_copy_target(name, name_len, out, out_cap);
    memcpy(out, name, name_len);
    rocke_copy_target(features, strlen(features), out + name_len, out_cap - name_len);
    return out;
}

const char* rocke_compiler_target_from_target_id(const char* target_id, char* out, size_t out_cap)
{
    if(!target_id || !out || out_cap == 0)
        return NULL;
    return rocke_write_compiler_target(target_id,
                                       rocke_compiler_processor_length(target_id),
                                       target_id + strcspn(target_id, ":"),
                                       out,
                                       out_cap);
}

const char* rocke_compiler_target_for_flavor(const char* target_id,
                                             const char* llvm_flavor,
                                             char* out,
                                             size_t out_cap,
                                             char* message,
                                             size_t message_cap)
{
    rocke_set_message(message, message_cap, "%s", "");
    if(!target_id || !llvm_flavor || !out || out_cap == 0)
        return NULL;
    size_t name_len = rocke_compiler_processor_length(target_id);
    const char* features = target_id + strcspn(target_id, ":");
    const char* name = target_id;
    if(rocke_arch_domain_rejects_processor(llvm_flavor, target_id, name_len))
    {
        const char* generic = rocke_row_facts_of(target_id, name_len);
        const int len = (int)name_len;
        if(generic == NULL
           || rocke_arch_domain_rejects_processor(llvm_flavor, generic, strlen(generic)))
        {
            rocke_set_message(message,
                              message_cap,
                              "the %s compiler does not accept the processor '%.*s', and its "
                              "arch_specs.json row points at no generic target that compiler "
                              "accepts -- compile with an LLVM flavor whose compiler accepts "
                              "'%.*s'",
                              llvm_flavor,
                              len,
                              target_id,
                              len,
                              target_id);
            return NULL;
        }
        rocke_set_message(message,
                          message_cap,
                          "the %s compiler does not accept the processor '%.*s'; compiling for "
                          "'%s' instead, the generic target its arch_specs.json row points at, "
                          "whose code objects load on '%.*s'",
                          llvm_flavor,
                          len,
                          target_id,
                          generic,
                          len,
                          target_id);
        name = generic;
        name_len = strlen(generic);
    }
    return rocke_write_compiler_target(name, name_len, features, out, out_cap);
}

const char* rocke_generic_arch_from_target_id(const char* target_id, char* out, size_t out_cap)
{
    if(!target_id || !out || out_cap == 0)
        return NULL;
    size_t base_len = rocke_processor_length(target_id);
    for(const rocke_ati_generic_row_t* row = rocke_ati_generic_targets; row->generic != NULL; ++row)
    {
        bool match
            = strlen(row->generic) == base_len && strncmp(target_id, row->generic, base_len) == 0;
        for(const char* const* member = row->members; !match && *member != NULL; ++member)
            match = strlen(*member) == base_len && strncmp(target_id, *member, base_len) == 0;
        if(match)
            return rocke_copy_target(row->generic, strlen(row->generic), out, out_cap);
    }
    return NULL;
}

const char* rocke_arch_from_isa(const char* isa, char* out, size_t out_cap)
{
    if(!isa || !out || out_cap == 0)
        return NULL;
    return rocke_base_arch_from_target_id(rocke_target_id_start(isa), out, out_cap);
}
