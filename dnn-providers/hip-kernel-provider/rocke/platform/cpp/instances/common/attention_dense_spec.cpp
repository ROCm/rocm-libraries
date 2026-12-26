// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/*
 * attention_dense_spec.cpp -- C port of library/kernels/common/
 * attention_dense_spec.py (see rocke/instance_attention_dense_spec.h).
 *
 * Reject reasons follow REASON STRINGS in the header. Python ints are
 * unbounded, so the 32-bit limit products are computed exactly with
 * ExactProduct (base-10**9 limbs, no __int128, so MSVC builds it), and a C
 * remainder is used only where its zero-ness matches Python's for every operand
 * sign (x % y == 0 holds in both languages for the same x, y != 0).
 */
#include "attention_dense_spec_internal.h"

#include <limits.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <initializer_list>
#include <string>
#include <vector>

#include "rocke/dtypes.h" /* rocke_normalize_dtype: Python's canonical dtype names */
#include "rocke/helper_rocke.helpers.attention_band.h" /* rocke_is_sliding_window_below_i32_far */
#include "rocke/helper_rocke.helpers.spec.h" /* rocke_kernel_name_join, ROCKE_SPEC_FAIL */
#include "rocke/helper_rocke.helpers.transforms.h" /* host magic division */
#include "rocke/helper_rocke.instances.common._attention_alibi.h" /* rocke_attn_alibi_mode_token */
#include "rocke/ir.h" /* rocke_py_str_repr */

const rocke_dense_tile_geometry_t ROCKE_DENSE_TILE_GEOMETRIES[ROCKE_DENSE_TILE_GEOMETRY_COUNT] = {
    {"default", ROCKE_DENSE_DEFAULT_BLOCK_M, ROCKE_DENSE_DEFAULT_BLOCK_N},
    {"bm128", 128, 64},
};

const char* const ROCKE_DENSE_SEGMENT_PARAMS[3]
    = {"segm_output_ptr", "segm_max_ptr", "segm_expsum_ptr"};

const char* const ROCKE_DENSE_STRIDE_PARAMS[ROCKE_DENSE_STRIDE_COUNT] = {"stride_q_batch",
                                                                         "stride_q_head",
                                                                         "stride_q_token",
                                                                         "stride_k_batch",
                                                                         "stride_k_head",
                                                                         "stride_k_token",
                                                                         "stride_v_batch",
                                                                         "stride_v_head",
                                                                         "stride_v_token",
                                                                         "stride_o_batch",
                                                                         "stride_o_head",
                                                                         "stride_o_token"};

const char* const ROCKE_DENSE_ADDITIVE_BIAS_STRIDE_PARAMS[3]
    = {"additive_bias_batch_stride", "additive_bias_head_stride", "additive_bias_sq_stride"};

namespace
{

bool streq(const char* a, const char* b)
{
    return a != NULL && b != NULL && strcmp(a, b) == 0;
}

/* Python repr() of an Optional[str]: "None", or rocke_py_str_repr. */
std::string py_repr(const char* s)
{
    if(s == NULL)
        return "None";
    std::string out(rocke_py_str_repr(s, NULL, 0), '\0');
    rocke_py_str_repr(s, &out[0], out.size() + 1);
    return out;
}

/* Python str(list_of_str), e.g. "['auto', 'qb_major']". */
std::string py_str_list(const char* const* items, size_t count)
{
    std::string out = "[";
    for(size_t i = 0; i < count; ++i)
    {
        if(i)
            out += ", ";
        out += py_repr(items[i]);
    }
    return out + "]";
}

/* Exact products of spec factors. Python ints are unbounded, so products and
 * error messages cannot narrow to 64 bits. Magnitude uses base-10**9 limbs. */
struct ExactProduct
{
    bool negative = false;
    bool zero = false;
    uint32_t limb[6] = {1};
    int n = 1;

    explicit ExactProduct(std::initializer_list<int64_t> factors)
    {
        for(int64_t f : factors)
        {
            if(f == 0)
                zero = true;
            if(f < 0)
                negative = !negative;
            const uint64_t m = f < 0 ? (uint64_t)(-(f + 1)) + 1u : (uint64_t)f;
            uint64_t carry = 0;
            for(int i = 0; i < n; ++i)
            {
                const uint64_t v = (uint64_t)limb[i] * m + carry;
                limb[i] = (uint32_t)(v % 1000000000u);
                carry = v / 1000000000u;
            }
            while(carry != 0 && n < 6)
            {
                limb[n++] = (uint32_t)(carry % 1000000000u);
                carry /= 1000000000u;
            }
            /* Five int32 factors (|f| <= 2**31) make at most a 47-digit product,
             * which fits the 6 limbs. A factor that overflows them must stop the
             * process, not compare wrongly. */
            if(carry != 0)
                abort();
        }
        if(zero)
        {
            negative = false;
            n = 1;
            limb[0] = 0;
        }
    }

    /* this >= t, for a non-negative t below 10**18. */
    bool at_least(uint64_t t) const
    {
        if(negative)
            return false;
        if(n >= 3)
            return true;
        const uint64_t v = (n == 2 ? (uint64_t)limb[1] * 1000000000u : 0) + limb[0];
        return v >= t;
    }

    /* Compare exact signed products without narrowing Python's unbounded ints. */
    int compare(const ExactProduct& other) const
    {
        if(negative != other.negative)
            return negative ? -1 : 1;
        if(n != other.n)
        {
            const int magnitude = n < other.n ? -1 : 1;
            return negative ? -magnitude : magnitude;
        }
        for(int i = n - 1; i >= 0; --i)
            if(limb[i] != other.limb[i])
            {
                const int magnitude = limb[i] < other.limb[i] ? -1 : 1;
                return negative ? -magnitude : magnitude;
            }
        return 0;
    }

    void str(char* out, size_t cap) const
    {
        size_t k = (size_t)snprintf(out, cap, "%s%u", negative ? "-" : "", limb[n - 1]);
        for(int i = n - 2; i >= 0 && k < cap; --i)
            k += (size_t)snprintf(out + k, cap - k, "%09u", limb[i]);
    }
};

/* partial_tile_reason(spec): which sequence length leaves a partial tile on a
 * ragged spec, or that both are already whole tiles. */
std::string partial_tile_reason(const rocke_attention_dense_spec_t* s)
{
    char buf[160];
    std::string out;
    if(s->seqlen_q % s->block_m != 0)
    {
        snprintf(buf,
                 sizeof(buf),
                 "seqlen_q %d is not a multiple of block_m %d",
                 s->seqlen_q,
                 s->block_m);
        out = buf;
    }
    if(s->seqlen_kv % s->block_n != 0)
    {
        snprintf(buf,
                 sizeof(buf),
                 "seqlen_kv %d is not a multiple of block_n %d",
                 s->seqlen_kv,
                 s->block_n);
        out += out.empty() ? "" : "; ";
        out += buf;
    }
    if(out.empty())
    {
        snprintf(buf,
                 sizeof(buf),
                 "ragged=True at seqlen_q %d and seqlen_kv %d, which are already multiples of "
                 "block_m %d and block_n %d",
                 s->seqlen_q,
                 s->seqlen_kv,
                 s->block_m,
                 s->block_n);
        out = buf;
    }
    return out;
}

bool contains(const char* const* items, size_t count, const char* s)
{
    for(size_t i = 0; i < count; ++i)
        if(streq(items[i], s))
            return true;
    return false;
}

int64_t dense_nqb(const rocke_attention_dense_spec_t* s)
{
    return rocke_floor_div((int64_t)s->seqlen_q + s->block_m - 1, s->block_m);
}

int64_t dense_gqa(const rocke_attention_dense_spec_t* s)
{
    return rocke_floor_div(s->num_query_heads, s->num_kv_heads);
}

int64_t dense_num_waves(const rocke_attention_dense_spec_t* s)
{
    return rocke_floor_div(s->block_m, 32);
}

/* The fields the accessors divide by are usable: see SPEC PRECONDITION. */
bool divisors_ok(const rocke_attention_dense_spec_t* s)
{
    return s != NULL && s->num_kv_heads != 0 && s->block_m != 0 && s->head_size != 0
           && s->chiplet_num_xcds != 0;
}

bool balance_causal(const rocke_attention_dense_spec_t* s)
{
    return s->causal && !(s->sliding_window > 0 && s->sliding_window < s->seqlen_kv);
}

/* AttentionDenseSpec._aligned_causal, with the concrete spec's lookahead veto
 * (gfx950: right_bound != 0) passed in. */
bool aligned_causal(const rocke_attention_dense_spec_t* s, bool lookahead)
{
    const bool moving_diagonal = s->causal_bottom_right && s->seqlen_q != s->seqlen_kv;
    return balance_causal(s) && !moving_diagonal && !s->ragged && !s->varlen && !lookahead;
}

/* A decode's extra constraint (Python Decode.check); NULL when it has none. */
typedef bool (*decode_check_fn)(const rocke_attention_dense_spec_t* s,
                                bool lookahead,
                                char* reason,
                                size_t cap);

/* Grid and fastdiv metadata share the registry used by checks and names. */
typedef void (*decode_grid_fn)(const rocke_attention_dense_spec_t*, int64_t out[3]);
struct DecodeInfo
{
    const char* name;
    const char* tag;
    decode_check_fn check;
    decode_grid_fn grid;
    const rocke_attention_dense_divisor_t* divisors[ROCKE_DENSE_MAX_FASTDIVISORS];
    bool gqa_head_bound;
};

const rocke_attention_dense_divisor_t k_batch = {"batch", "batch_magic", "batch_shift"};
const rocke_attention_dense_divisor_t k_heads
    = {"num_query_heads", "num_query_heads_magic", "num_query_heads_shift"};
const rocke_attention_dense_divisor_t k_gqa = {"gqa", "gqa_magic", "gqa_shift"};
const rocke_attention_dense_divisor_t k_nqb = {"nqb", "nqb_magic", "nqb_shift"};

void grid_qb_minor(const rocke_attention_dense_spec_t* s, int64_t out[3])
{
    out[0] = dense_nqb(s);
    out[1] = s->num_query_heads;
    out[2] = s->batch;
}

void grid_bt_hkv_minor(const rocke_attention_dense_spec_t* s, int64_t out[3])
{
    out[0] = s->batch;
    out[1] = s->num_query_heads;
    out[2] = dense_nqb(s);
}

void grid_hq_minor_swz(const rocke_attention_dense_spec_t* s, int64_t out[3])
{
    out[0] = (int64_t)s->chiplet_num_xcds * dense_nqb(s);
    out[1] = rocke_floor_div(s->num_query_heads, s->chiplet_num_xcds);
    out[2] = s->batch;
}

bool check_np_hq_minor_swz(const rocke_attention_dense_spec_t* s, bool, char* reason, size_t cap)
{
    if(s->num_query_heads % s->chiplet_num_xcds != 0)
        ROCKE_SPEC_FAIL(
            reason,
            cap,
            "hq_minor_swz needs num_query_heads (%d) divisible by chiplet_num_xcds (%d)",
            s->num_query_heads,
            s->chiplet_num_xcds);
    return true;
}

/* heads_and_ctas_split_over_xcds: num_query_heads and num_persistent both divide
 * by chiplet_num_xcds, the rule of every decode that gives each XCD its own band
 * of Q heads and an equal share of the CTAs. */
bool heads_and_ctas_split_over_xcds(const rocke_attention_dense_spec_t* s)
{
    return s->num_query_heads % s->chiplet_num_xcds == 0
           && s->num_persistent % s->chiplet_num_xcds == 0;
}

bool check_hq_minor_swz(const rocke_attention_dense_spec_t* s, bool, char* reason, size_t cap)
{
    if(!heads_and_ctas_split_over_xcds(s))
        ROCKE_SPEC_FAIL(reason,
                        cap,
                        "hq_minor_swz needs num_query_heads and num_persistent divisible by %d",
                        s->chiplet_num_xcds);
    if(balance_causal(s) && dense_nqb(s) % 2 != 0)
        ROCKE_SPEC_FAIL(reason,
                        cap,
                        "hq_minor_swz needs an even number of query blocks under causal "
                        "masking without a sliding window");
    return true;
}

bool check_xcd_local(const rocke_attention_dense_spec_t* s, bool, char* reason, size_t cap)
{
    if(!heads_and_ctas_split_over_xcds(s))
        ROCKE_SPEC_FAIL(reason,
                        cap,
                        "xcd_local needs num_query_heads and num_persistent divisible by "
                        "chiplet_num_xcds %d, got num_query_heads %d, num_persistent %d",
                        s->chiplet_num_xcds,
                        s->num_query_heads,
                        s->num_persistent);
    return true;
}

/* _aligned_causal_error: the pair decodes need persistent causal attention, no
 * lookahead, on the plain dense layout. */
bool check_aligned_pair(const rocke_attention_dense_spec_t* s,
                        bool lookahead,
                        const char* name,
                        char* reason,
                        size_t cap)
{
    if(!s->persistent || !s->causal || lookahead)
        ROCKE_SPEC_FAIL(reason, cap, "%s requires persistent causal attention", name);
    if(s->ragged || s->varlen || s->paged)
        ROCKE_SPEC_FAIL(reason, cap, "%s is validated only for aligned dense attention", name);
    return true;
}

bool check_gqa_pair(const rocke_attention_dense_spec_t* s, bool lookahead, char* reason, size_t cap)
{
    if(!check_aligned_pair(s, lookahead, "gqa_pair", reason, cap))
        return false;
    const int64_t nqb = dense_nqb(s);
    if(nqb % 2 != 0 || dense_gqa(s) % 2 != 0)
        ROCKE_SPEC_FAIL(reason, cap, "gqa_pair requires even NQB and even GQA ratio");
    const ExactProduct expected({nqb, s->num_kv_heads, s->batch});
    if(expected.compare(ExactProduct({s->num_persistent})) != 0)
    {
        char expected_text[64];
        expected.str(expected_text, sizeof(expected_text));
        ROCKE_SPEC_FAIL(reason,
                        cap,
                        "gqa_pair requires num_persistent == NQB*Hkv*B (%s), got %d",
                        expected_text,
                        s->num_persistent);
    }
    return true;
}

bool check_gqa_pair_2phase(const rocke_attention_dense_spec_t* s,
                           bool lookahead,
                           char* reason,
                           size_t cap)
{
    if(!check_aligned_pair(s, lookahead, "gqa_pair_2phase", reason, cap))
        return false;
    const int64_t nqb = dense_nqb(s);
    const int64_t gqa = dense_gqa(s);
    if(nqb % 2 != 0 || gqa < 2)
        ROCKE_SPEC_FAIL(reason, cap, "gqa_pair_2phase requires even NQB and GQA ratio >= 2");
    const ExactProduct expected({nqb / 2, s->num_kv_heads, s->batch, gqa});
    if(expected.compare(ExactProduct({s->num_persistent})) != 0)
    {
        char expected_text[64];
        expected.str(expected_text, sizeof(expected_text));
        ROCKE_SPEC_FAIL(reason,
                        cap,
                        "gqa_pair_2phase requires num_persistent == W/2 (%s), got %d",
                        expected_text,
                        s->num_persistent);
    }
    return true;
}

/* PERSIST_DECODES and NONPERSIST_DECODES. The only place a decode is named. */
const DecodeInfo k_persist_decodes[] = {
    {"qb_major", "", NULL, NULL, {&k_batch, &k_heads, &k_gqa}, false},
    {"hkv_major", "hkvmaj", NULL, NULL, {&k_batch, &k_gqa, &k_nqb}, false},
    {"bt_hkv_minor", "bthkvmin", NULL, NULL, {&k_batch, &k_heads, NULL}, true},
    {"hq_minor_swz", "hqminswz", check_hq_minor_swz, NULL, {&k_nqb, &k_heads, &k_gqa}, false},
    {"gqa_pair", "gqapair", check_gqa_pair, NULL, {NULL, NULL, NULL}, false},
    {"gqa_pair_2phase", "gqapair2", check_gqa_pair_2phase, NULL, {NULL, NULL, NULL}, false},
    {"xcd_local", "xcdlb", check_xcd_local, NULL, {&k_nqb, &k_heads, &k_gqa}, false},
};
const DecodeInfo k_nonpersist_decodes[] = {
    {"qb_minor", "", NULL, grid_qb_minor, {NULL, NULL, NULL}, false},
    {"bt_hkv_minor", "npbthkvmin", NULL, grid_bt_hkv_minor, {NULL, NULL, NULL}, false},
    {"hq_minor_swz",
     "nphqminswz",
     check_np_hq_minor_swz,
     grid_hq_minor_swz,
     {NULL, NULL, NULL},
     false},
};

template <size_t N>
const DecodeInfo* find_decode(const DecodeInfo (&table)[N], const char* name)
{
    for(const DecodeInfo& d : table)
        if(streq(d.name, name))
            return &d;
    return NULL;
}

/* supported_*_decodes() of the base class: "auto" plus the registry, sorted
 * (Python's sorted() order in the reject reason). */
template <size_t N>
std::vector<const char*> sorted_names(const DecodeInfo (&table)[N])
{
    std::vector<const char*> names{"auto"};
    for(const DecodeInfo& d : table)
        names.push_back(d.name);
    std::sort(
        names.begin(), names.end(), [](const char* a, const char* b) { return strcmp(a, b) < 0; });
    return names;
}

const std::vector<const char*>& base_persist_names()
{
    static const std::vector<const char*> names = sorted_names(k_persist_decodes);
    return names;
}

const std::vector<const char*>& base_nonpersist_names()
{
    static const std::vector<const char*> names = sorted_names(k_nonpersist_decodes);
    return names;
}

/* The decode the active grid uses: membership in the concrete type's list, then
 * the registry entry and its check. A name the type lists but this file does
 * not implement is rejected (Python raises KeyError there), never accepted
 * unchecked. */
template <size_t N>
bool check_decode(const DecodeInfo (&table)[N],
                  const char* field,
                  const char* value,
                  const rocke_attention_dense_spec_t* s,
                  bool lookahead,
                  char* reason,
                  size_t cap)
{
    if(streq(value, "auto"))
        return true;
    const DecodeInfo* d = find_decode(table, value);
    if(d == NULL)
        ROCKE_SPEC_FAIL(
            reason, cap, "%s %s is not implemented by the C++ port", field, py_repr(value).c_str());
    return d->check == NULL || d->check(s, lookahead, reason, cap);
}

} // namespace

rocke_attention_dense_spec_t rocke_attention_dense_spec_default(void)
{
    rocke_attention_dense_spec_t s;
    memset(&s, 0, sizeof(s));
    s.causal = true;
    s.dtype = "bf16";
    s.sliding_window = 0;
    s.ragged = false;
    s.varlen = false;
    s.block_m = ROCKE_DENSE_DEFAULT_BLOCK_M;
    s.block_n = ROCKE_DENSE_DEFAULT_BLOCK_N;
    s.waves_per_eu = 2;
    s.lds_k_group_pad = 8;
    s.persistent = false;
    s.num_persistent = 256;
    s.interleave = false;
    s.persist_decode = "auto";
    s.lazy_rescale = true;
    s.paged = false;
    s.block_size = 0;
    s.num_kv_blocks = 0;
    s.use_sinks = false;
    s.causal_bottom_right = false;
    s.nonpersist_decode = "auto";
    s.chiplet_num_xcds = 8;
    s.use_alibi = false;
    s.alibi_mode = "auto";
    return s;
}

rocke_attention_dense_traits_t rocke_attention_dense_traits_base(void)
{
    rocke_attention_dense_traits_t t;
    t.type_name = "AttentionDenseSpec";
    t.supports_noncausal_window = false;
    t.supports_noncausal_cross_length_ragged = false;
    t.persist_decodes = base_persist_names().data();
    t.num_persist_decodes = base_persist_names().size();
    t.nonpersist_decodes = base_nonpersist_names().data();
    t.num_nonpersist_decodes = base_nonpersist_names().size();
    return t;
}

bool rocke_attention_dense_spec_validate(const rocke_attention_dense_spec_t* s,
                                         const rocke_attention_dense_traits_t* t,
                                         bool lookahead,
                                         char* reason,
                                         size_t cap)
{
    return rocke_dense_detail::validate(
        s, t, lookahead, rocke_dense_detail::base_kv_elem_bytes, reason, cap);
}

bool rocke_dense_detail::validate(const rocke_attention_dense_spec_t* s,
                                  const rocke_attention_dense_traits_t* t,
                                  bool lookahead,
                                  int kv_elem_bytes,
                                  char* reason,
                                  size_t cap)
{
    if(s == NULL || t == NULL)
        ROCKE_SPEC_FAIL(reason, cap, "attention dense spec is NULL");
    if((t->num_persist_decodes != 0 && t->persist_decodes == NULL)
       || (t->num_nonpersist_decodes != 0 && t->nonpersist_decodes == NULL))
        ROCKE_SPEC_FAIL(reason, cap, "attention dense decode list is NULL");

    if(!streq(s->dtype, "bf16") && !streq(s->dtype, "fp16"))
        ROCKE_SPEC_FAIL(reason,
                        cap,
                        "dtype must be one of ['bf16', 'fp16'], got %s",
                        s->dtype != NULL ? s->dtype : "None");
    if(s->block_m <= 0)
        ROCKE_SPEC_FAIL(reason, cap, "block_m must be positive, got %d", s->block_m);
    if(s->block_n <= 0 || s->block_n % 32 != 0)
        ROCKE_SPEC_FAIL(
            reason, cap, "block_n must be a positive multiple of 32, got %d", s->block_n);
    if(s->head_size != 64 && s->head_size != 128)
        ROCKE_SPEC_FAIL(reason, cap, "head_size must be 64 or 128, got %d", s->head_size);
    if(s->lds_k_group_pad < 0 || s->lds_k_group_pad % 8 != 0)
        ROCKE_SPEC_FAIL(reason,
                        cap,
                        "lds_k_group_pad must be a non-negative multiple of 8 bf16 elements (16 "
                        "bytes) so the K group pitch stays ds_read_b128-aligned, got %d",
                        s->lds_k_group_pad);
    if(s->causal_bottom_right)
    {
        if(!s->causal)
            ROCKE_SPEC_FAIL(reason, cap, "causal_bottom_right requires causal=True");
        if(s->seqlen_q > s->seqlen_kv)
            ROCKE_SPEC_FAIL(reason,
                            cap,
                            "causal_bottom_right requires seqlen_q <= seqlen_kv, got %d > %d",
                            s->seqlen_q,
                            s->seqlen_kv);
    }

    if(s->ragged)
    {
        if(s->seqlen_q <= 0 || s->seqlen_kv <= 0)
            ROCKE_SPEC_FAIL(reason, cap, "ragged requires positive seqlen_q/seqlen_kv");
        if(s->seqlen_q != s->seqlen_kv && !s->causal && !t->supports_noncausal_cross_length_ragged)
            ROCKE_SPEC_FAIL(reason,
                            cap,
                            "ragged is self-attention only (seqlen_q == seqlen_kv) unless causal "
                            "(top-left or bottom-right) is set, got %d != %d",
                            s->seqlen_q,
                            s->seqlen_kv);
        if(s->varlen)
            ROCKE_SPEC_FAIL(reason, cap, "ragged is not supported with varlen");
        if(s->sliding_window > 0)
            ROCKE_SPEC_FAIL(reason,
                            cap,
                            "NOT_YET_IMPLEMENTED: sliding_window needs whole tiles: %s (the "
                            "partial-tile path has no "
                            "window mask)",
                            partial_tile_reason(s).c_str());
    }
    else
    {
        if(s->seqlen_q % s->block_m != 0)
            ROCKE_SPEC_FAIL(reason,
                            cap,
                            "seqlen_q must be a multiple of block_m=%d, got %d",
                            s->block_m,
                            s->seqlen_q);
        if(s->seqlen_kv % s->block_n != 0)
            ROCKE_SPEC_FAIL(reason,
                            cap,
                            "seqlen_kv must be a multiple of block_n=%d, got %d",
                            s->block_n,
                            s->seqlen_kv);
    }

    /* 64-bit remainder: INT_MIN % -1 is undefined in 32 bits. */
    if(s->num_kv_heads == 0 || (int64_t)s->num_query_heads % (int64_t)s->num_kv_heads != 0)
        ROCKE_SPEC_FAIL(reason,
                        cap,
                        "num_query_heads (%d) must be a positive multiple of num_kv_heads (%d)",
                        s->num_query_heads,
                        s->num_kv_heads);
    if(!contains(t->persist_decodes, t->num_persist_decodes, s->persist_decode))
        ROCKE_SPEC_FAIL(reason,
                        cap,
                        "persist_decode must be one of %s, got %s",
                        py_str_list(t->persist_decodes, t->num_persist_decodes).c_str(),
                        py_repr(s->persist_decode).c_str());
    if(!contains(t->nonpersist_decodes, t->num_nonpersist_decodes, s->nonpersist_decode))
        ROCKE_SPEC_FAIL(reason,
                        cap,
                        "nonpersist_decode must be one of %s, got %s",
                        py_str_list(t->nonpersist_decodes, t->num_nonpersist_decodes).c_str(),
                        py_repr(s->nonpersist_decode).c_str());
    if(s->chiplet_num_xcds <= 0)
        ROCKE_SPEC_FAIL(
            reason, cap, "chiplet_num_xcds must be positive, got %d", s->chiplet_num_xcds);
    if(s->persistent)
    {
        if(s->num_persistent <= 0)
            ROCKE_SPEC_FAIL(
                reason, cap, "num_persistent must be positive, got %d", s->num_persistent);
        if(!check_decode(
               k_persist_decodes, "persist_decode", s->persist_decode, s, lookahead, reason, cap))
            return false;
    }
    else if(!check_decode(k_nonpersist_decodes,
                          "nonpersist_decode",
                          s->nonpersist_decode,
                          s,
                          lookahead,
                          reason,
                          cap))
        return false;
    if(s->sliding_window < 0)
        ROCKE_SPEC_FAIL(reason, cap, "sliding_window must be >= 0, got %d", s->sliding_window);
    // The kernels build q - sliding_window in i32 (the window's first key).
    if(!rocke_is_sliding_window_below_i32_far(s->sliding_window, reason, cap))
        return false;
    if(s->sliding_window > 0)
    {
        if(!s->causal && !t->supports_noncausal_window)
            ROCKE_SPEC_FAIL(reason, cap, "sliding_window>0 requires causal=True");
        if(s->sliding_window % s->block_n != 0)
            ROCKE_SPEC_FAIL(reason,
                            cap,
                            "sliding_window (%d) must be a multiple of block_n=%d",
                            s->sliding_window,
                            s->block_n);
    }
    if(s->varlen)
    {
        if(s->persistent)
            ROCKE_SPEC_FAIL(reason, cap, "varlen is not supported with persistent=True");
        if(!s->causal)
            ROCKE_SPEC_FAIL(reason, cap, "varlen requires causal=True");
    }
    if(s->waves_per_eu < 1 || s->waves_per_eu > 8)
        ROCKE_SPEC_FAIL(reason, cap, "waves_per_eu must be in [1, 8], got %d", s->waves_per_eu);

    if(s->paged)
    {
        if(s->block_size <= 0)
            ROCKE_SPEC_FAIL(reason, cap, "paged=True requires block_size > 0");
        if((s->block_size & (s->block_size - 1)) != 0)
            ROCKE_SPEC_FAIL(
                reason, cap, "paged block_size (%d) must be a power of two", s->block_size);
        if(s->block_size < 16)
            ROCKE_SPEC_FAIL(reason, cap, "paged block_size (%d) must be >= 16", s->block_size);
        if(s->block_n % s->block_size != 0)
            ROCKE_SPEC_FAIL(reason,
                            cap,
                            "block_n (%d) must be a multiple of page block_size (%d)",
                            s->block_n,
                            s->block_size);
        const int num_waves = (int)dense_num_waves(s);
        if(num_waves < 1 || num_waves > s->block_n)
            ROCKE_SPEC_FAIL(
                reason, cap, "paged tile requires 1..%d waves, got %d", s->block_n, num_waves);
        const int rows_per_wave = s->block_n / num_waves;
        if(s->block_size < rows_per_wave)
            ROCKE_SPEC_FAIL(reason,
                            cap,
                            "paged block_size (%d) must be >= and a multiple of ROWS_PER_WAVE (%d)",
                            s->block_size,
                            rows_per_wave);
        if(s->block_size % rows_per_wave != 0)
            ROCKE_SPEC_FAIL(reason,
                            cap,
                            "paged block_size (%d) must be >= and a multiple of ROWS_PER_WAVE (%d)",
                            s->block_size,
                            rows_per_wave);
        if(s->num_kv_blocks <= 0)
            ROCKE_SPEC_FAIL(reason, cap, "paged=True requires num_kv_blocks > 0");
        const ExactProduct cache_bytes(
            {s->num_kv_blocks, s->block_size, s->num_kv_heads, s->head_size, kv_elem_bytes});
        if(cache_bytes.at_least(2147483648u))
        {
            char num[64];
            cache_bytes.str(num, sizeof(num));
            ROCKE_SPEC_FAIL(reason, cap, "paged cache %s B exceeds i32 addressing (2 GiB)", num);
        }
        if(s->batch != 1)
            ROCKE_SPEC_FAIL(reason, cap, "paged multi-sequence (batch>1) not yet implemented");
        if(s->varlen)
            ROCKE_SPEC_FAIL(reason, cap, "paged varlen not yet implemented (single-seq only)");
        if(s->persistent)
            ROCKE_SPEC_FAIL(reason,
                            cap,
                            "paged + persistent not yet implemented (persistent builder is "
                            "contiguous-only)");
        if(!streq(s->dtype, "fp16") && !streq(s->dtype, "bf16"))
            ROCKE_SPEC_FAIL(reason, cap, "paged not yet implemented for dtype=%s", s->dtype);
        /* The padded keys of a partial KV tile would read stale page rows (or block 0)
         * instead of the zeros the contiguous bound gives. */
        if(s->seqlen_kv % s->block_n != 0)
            ROCKE_SPEC_FAIL(reason,
                            cap,
                            "paged needs whole KV tiles: seqlen_kv (%d) must be a multiple of "
                            "block_n (%d)",
                            s->seqlen_kv,
                            s->block_n);
        if(!s->causal)
            ROCKE_SPEC_FAIL(reason, cap, "paged attention is causal-only");
        /* The shifted diagonal is untested with paged K/V on both arches. */
        if(s->causal_bottom_right)
            ROCKE_SPEC_FAIL(reason, cap, "causal_bottom_right is not yet supported with paged KV");
    }
    {
        char msg[ROCKE_ATTENTION_DENSE_REASON_CAP];
        const char* why
            = rocke_attn_alibi_check_dense_mode(s->alibi_mode, s->use_alibi, msg, sizeof(msg));
        if(why != NULL)
            ROCKE_SPEC_FAIL(reason, cap, "%s", why);
    }
    if(s->use_alibi)
    {
        if(s->paged)
            ROCKE_SPEC_FAIL(reason, cap, "use_alibi is not yet supported with paged");
        if(s->varlen)
            ROCKE_SPEC_FAIL(reason, cap, "use_alibi is not yet supported with varlen");
        /* Python _alibi_anchor_is_query (gfx950 adds right_bound == 0: !lookahead).
         * The sink logit has no positional term, so it needs the exact
         * slope * (j - i): the kernels anchor each row at its diagonal on top-left
         * causal masks with right bound 0 only. */
        if(s->use_sinks && !(s->causal && !s->causal_bottom_right && !lookahead))
            ROCKE_SPEC_FAIL(reason,
                            cap,
                            "use_alibi with use_sinks needs a top-left causal mask with "
                            "right bound 0");
        /* Python's next check, ALiBi with causal_bottom_right and emit_lse, reads
         * the arch field emit_lse, so the arch validators run it. */
    }
    if(s->use_sinks && s->paged)
        ROCKE_SPEC_FAIL(reason, cap, "use_sinks is not yet supported with paged KV");
    if(s->use_sinks && s->varlen)
        ROCKE_SPEC_FAIL(reason, cap, "use_sinks is not yet supported with varlen");
    return true;
}

int rocke_attention_dense_spec_num_waves(const rocke_attention_dense_spec_t* s)
{
    return divisors_ok(s) ? (int)dense_num_waves(s) : 0;
}

int rocke_attention_dense_spec_num_queries_per_kv(const rocke_attention_dense_spec_t* s)
{
    return divisors_ok(s) ? (int)dense_gqa(s) : 0;
}

const char*
    rocke_attention_dense_spec_resolved_persist_decode(const rocke_attention_dense_spec_t* s,
                                                       bool lookahead)
{
    if(!divisors_ok(s))
        return NULL;
    if(!streq(s->persist_decode, "auto"))
        return s->persist_decode;

    const int64_t gqa = dense_gqa(s);
    const int64_t nqb = dense_nqb(s);
    if(aligned_causal(s, lookahead))
    {
        if(s->interleave)
            return "qb_major";
        /* Python: PERSIST_DECODES["hq_minor_swz"].check(self) is None -- the same
         * check an explicit hq_minor_swz runs, so the two cannot drift apart. */
        if(gqa == 1 && check_hq_minor_swz(s, lookahead, NULL, 0))
        {
            const ExactProduct work({nqb, s->num_query_heads, s->batch});
            const ExactProduct threshold({8, s->num_persistent});
            if(work.compare(threshold) > 0)
                return "hq_minor_swz";
        }
        if(s->batch < s->chiplet_num_xcds)
            return "bt_hkv_minor";
    }

    const ExactProduct per_hkv({gqa, nqb, s->batch});
    const ExactProduct threshold({2, s->num_persistent});
    if(gqa > 1 && per_hkv.compare(threshold) >= 0)
        return "hkv_major";
    return "qb_major";
}

const char*
    rocke_attention_dense_spec_resolved_nonpersist_decode(const rocke_attention_dense_spec_t* s,
                                                          bool lookahead)
{
    if(!divisors_ok(s))
        return NULL;
    if(!streq(s->nonpersist_decode, "auto"))
        return s->nonpersist_decode;
    if(!aligned_causal(s, lookahead))
        return "qb_minor";

    const int64_t nqb = dense_nqb(s);
    if(!s->paged && s->num_query_heads == s->num_kv_heads
       && s->num_query_heads % s->chiplet_num_xcds == 0 && nqb >= 16)
    {
        const ExactProduct work({s->batch, s->num_query_heads, nqb});
        if(work.at_least(8192))
            return "hq_minor_swz";
    }
    return "bt_hkv_minor";
}

const char* rocke_attention_dense_spec_resolved_alibi_mode(const rocke_attention_dense_spec_t* s,
                                                           const char* auto_mode)
{
    if(s == NULL || !s->use_alibi)
        return NULL;
    if(s->alibi_mode != NULL && strcmp(s->alibi_mode, "auto") != 0)
        return s->alibi_mode;
    return auto_mode;
}

bool rocke_dense_detail::validate_alibi_lse(const rocke_attention_dense_spec_t& base,
                                            bool emit_lse,
                                            char* reason,
                                            size_t cap)
{
    if(base.use_alibi && base.causal_bottom_right && emit_lse)
        ROCKE_SPEC_FAIL(
            reason, cap, "use_alibi with causal_bottom_right does not support emit_lse");
    return true;
}

bool rocke_dense_detail::set_alibi_name_part(const char* resolved_mode,
                                             rocke_attention_dense_name_parts_t* out)
{
    if(resolved_mode == NULL)
        return true;
    const char* token = rocke_attn_alibi_mode_token(resolved_mode);
    if(token == NULL)
        return false;
    snprintf(out->alibi, sizeof(out->alibi), "am%s", token);
    return true;
}

rocke_status_t rocke_attention_dense_name_parts_base(const rocke_attention_dense_spec_t* s,
                                                     bool lookahead,
                                                     rocke_attention_dense_name_parts_t* out)
{
    if(!divisors_ok(s) || out == NULL)
        return ROCKE_ERR_VALUE;
    memset(out, 0, sizeof(*out));
    out->head_parts = true;
    out->shape_parts = true;
    if(s->lazy_rescale)
        snprintf(
            out->algorithm[out->num_algorithm++], ROCKE_ATTENTION_DENSE_NAME_PART_CAP, "lazyrs");
    /* An unregistered decode has no tag. "" is qb_major's / qb_minor's real tag,
     * so falling back to it would give two block orders one symbol. */
    const DecodeInfo* p = find_decode(
        k_persist_decodes, rocke_attention_dense_spec_resolved_persist_decode(s, lookahead));
    const DecodeInfo* np = find_decode(
        k_nonpersist_decodes, rocke_attention_dense_spec_resolved_nonpersist_decode(s, lookahead));
    if((s->persistent && p == NULL) || (!s->persistent && np == NULL))
        return ROCKE_ERR_VALUE;
    snprintf(out->persist_decode, sizeof(out->persist_decode), "%s", p != NULL ? p->tag : "");
    snprintf(
        out->nonpersist_decode, sizeof(out->nonpersist_decode), "%s", np != NULL ? np->tag : "");
    const char* alibi_mode = rocke_attention_dense_spec_resolved_alibi_mode(
        s, ROCKE_ATTENTION_DENSE_BASE_AUTO_ALIBI_MODE);
    return rocke_dense_detail::set_alibi_name_part(alibi_mode, out) ? ROCKE_OK : ROCKE_ERR_VALUE;
}

rocke_status_t rocke_attention_dense_kernel_name(const rocke_attention_dense_spec_t* s,
                                                 const rocke_attention_dense_name_parts_t* np,
                                                 char* out,
                                                 size_t out_cap)
{
    return rocke_dense_detail::kernel_name(s, np, NULL, out, out_cap);
}

rocke_status_t rocke_dense_detail::kernel_name(const rocke_attention_dense_spec_t* s,
                                               const rocke_attention_dense_name_parts_t* np,
                                               const char* kv_storage_token,
                                               char* out,
                                               size_t out_cap)
{
    if(!divisors_ok(s) || np == NULL || out == NULL || s->dtype == NULL)
        return ROCKE_ERR_VALUE;
    for(int count : {np->num_layout, np->num_band, np->num_algorithm})
        if(count < 0 || count > ROCKE_ATTENTION_DENSE_MAX_NAME_PARTS)
            return ROCKE_ERR_VALUE;

    enum
    {
        CAP = ROCKE_ATTENTION_DENSE_NAME_PART_CAP,
        /* The fixed tokens plus three full hook lists. */
        MAX_PARTS = 24 + 3 * ROCKE_ATTENTION_DENSE_MAX_NAME_PARTS
    };
    /* Python kernel_name()'s parts list, in order. The name is the kernel's
     * identity, so a part that does not fit is an error, never a shorter name. */
    char buf[MAX_PARTS][CAP];
    const char* parts[MAX_PARTS];
    size_t n = 0;
    bool truncated = false;
    auto add = [&](const char* fmt, ...) {
        if(n == MAX_PARTS)
        {
            truncated = true;
            return;
        }
        va_list ap;
        va_start(ap, fmt);
        const int len = vsnprintf(buf[n], CAP, fmt, ap);
        va_end(ap);
        if(len < 0 || len >= CAP)
            truncated = true;
        parts[n] = buf[n];
        ++n;
    };
    auto add_list = [&](const char(*items)[CAP], int count) {
        for(int i = 0; i < count; ++i)
        {
            if(memchr(items[i], '\0', CAP) == NULL)
                truncated = true;
            else
                add("%s", items[i]);
        }
    };
    auto add_tag = [&](const char(&tag)[CAP]) {
        if(memchr(tag, '\0', CAP) == NULL)
            truncated = true;
        else if(tag[0] != '\0')
            add("%s", tag);
    };

    add("d%d", s->head_size);
    if(np->head_parts)
    {
        add("hq%d", s->num_query_heads);
        add("kv%d", s->num_kv_heads);
    }
    add("bn%d", s->block_n);
    add("%s", s->dtype);
    if(kv_storage_token != NULL)
        add("%s", kv_storage_token);
    if(s->block_m != ROCKE_DENSE_DEFAULT_BLOCK_M)
        add("bm%d", s->block_m);
    if(128 / s->head_size > 1)
        add("kpad%d", s->lds_k_group_pad);
    add_list(np->layout, np->num_layout);
    if(np->shape_parts)
    {
        add("sq%d", s->seqlen_q);
        add("sk%d", s->seqlen_kv);
    }
    add("%s", s->causal ? "causal" : "full");
    if(s->causal_bottom_right)
        add("br");
    add_list(np->band, np->num_band);
    if(s->ragged)
        add("ragged");
    if(s->sliding_window > 0)
        add("swa%d", s->sliding_window);
    if(s->use_sinks)
        add("sinks");
    if(s->use_alibi)
    {
        add("alibi");
        add_tag(np->alibi);
    }
    if(s->varlen)
        add("varlen");
    if(s->paged)
    {
        add("pgd%d", s->block_size);
        add("nb%d", s->num_kv_blocks);
    }
    add_list(np->algorithm, np->num_algorithm);
    if(s->persistent)
    {
        add("persist%d", s->num_persistent);
        add_tag(np->persist_decode);
        if(s->interleave)
            add("intl");
    }
    else
        add_tag(np->nonpersist_decode);
    if(s->chiplet_num_xcds != 8)
        add("xcd%d", s->chiplet_num_xcds);
    if(truncated)
        return ROCKE_ERR_VALUE;
    return rocke_kernel_name_join(
        "rocke_attention_dense", parts, n, NULL, NULL, 0, out, out_cap, NULL);
}

bool rocke_attention_dense_spec_preflight(const rocke_attention_dense_spec_t* s,
                                          const rocke_attention_dense_traits_t* t,
                                          bool lookahead,
                                          rocke_attention_dense_validate_fn arch_validate,
                                          const void* ctx,
                                          char* reason,
                                          size_t cap)
{
    return rocke_dense_detail::preflight(
        s, t, lookahead, rocke_dense_detail::base_kv_elem_bytes, arch_validate, ctx, reason, cap);
}

bool rocke_dense_detail::preflight(const rocke_attention_dense_spec_t* s,
                                   const rocke_attention_dense_traits_t* t,
                                   bool lookahead,
                                   int kv_elem_bytes,
                                   rocke_attention_dense_validate_fn arch_validate,
                                   const void* ctx,
                                   char* reason,
                                   size_t cap)
{
    if(s == NULL || t == NULL || t->type_name == NULL)
        ROCKE_SPEC_FAIL(reason, cap, "attention dense spec, traits or type_name is NULL");

    /* 1. Re-run the concrete type's validators: the base __post_init__ on this
     * same spec, then the arch's own fields. Both Python subclasses call
     * super().__post_init__() first, so the first failing reason is the same. */
    /* Sized for the caller's buffer, so only `reason` decides truncation. */
    std::vector<char> why(std::max(cap, (size_t)ROCKE_ATTENTION_DENSE_REASON_CAP), '\0');
    if(!validate(s, t, lookahead, kv_elem_bytes, why.data(), why.size())
       || (arch_validate != NULL && !arch_validate(ctx, why.data(), why.size())))
        ROCKE_SPEC_FAIL(reason, cap, "invalid %s: %s", t->type_name, why.data());

    /* 2. Positive extents. */
    const struct
    {
        const char* name;
        int value;
    } extents[] = {
        {"batch", s->batch},
        {"seqlen_q", s->seqlen_q},
        {"seqlen_kv", s->seqlen_kv},
        {"num_query_heads", s->num_query_heads},
        {"num_kv_heads", s->num_kv_heads},
        {"head_size", s->head_size},
    };
    for(const auto& e : extents)
        if(e.value <= 0)
            ROCKE_SPEC_FAIL(reason, cap, "%s must be positive, got %d", e.name, e.value);

    /* 3. block_n divides the query tile. */
    if(s->block_m % s->block_n != 0)
        ROCKE_SPEC_FAIL(reason,
                        cap,
                        "block_n must divide the %d-row query tile (got block_n=%d; the spec also "
                        "requires block_n %% 32 == 0, so use 32, 64, 128 or 256). Load-bearing for "
                        "causal=True, where n_per = %d // block_n floors and drops keys",
                        s->block_m,
                        s->block_n,
                        s->block_m);

    /* 4. 32-bit addressing. */
    const ExactProduct kv_bytes(
        {s->batch, s->seqlen_kv, s->num_kv_heads, s->head_size, kv_elem_bytes});
    if(kv_bytes.at_least((uint64_t)ROCKE_ATTENTION_DENSE_INT32_LIMIT))
    {
        char num[64];
        kv_bytes.str(num, sizeof(num));
        ROCKE_SPEC_FAIL(reason,
                        cap,
                        "K/V extent is %s B, at or past the 32-bit buffer-resource limit (%lld B)",
                        num,
                        ROCKE_ATTENTION_DENSE_INT32_LIMIT);
    }
    /* A ragged Q goes through a buffer resource whose num_records AND voffset are both
     * i32 BYTES, so the ceiling is half the element count the element-offset paths get.
     * O stays element-addressed even here. */
    if(s->ragged)
    {
        const ExactProduct qo_bytes({s->batch, s->seqlen_q, s->num_query_heads, s->head_size, 2});
        if(qo_bytes.at_least((uint64_t)ROCKE_ATTENTION_DENSE_INT32_LIMIT))
        {
            char num[64];
            qo_bytes.str(num, sizeof(num));
            ROCKE_SPEC_FAIL(
                reason,
                cap,
                "Q/O extent is %s B, at or past the 32-bit buffer-resource limit (%lld B)",
                num,
                ROCKE_ATTENTION_DENSE_INT32_LIMIT);
        }
    }
    else
    {
        const ExactProduct qo_elems({s->batch, s->seqlen_q, s->num_query_heads, s->head_size});
        if(qo_elems.at_least((uint64_t)ROCKE_ATTENTION_DENSE_INT32_LIMIT))
        {
            char num[64];
            qo_elems.str(num, sizeof(num));
            ROCKE_SPEC_FAIL(
                reason,
                cap,
                "Q/O extent is %s elements, at or past the 32-bit addressing limit (%lld)",
                num,
                ROCKE_ATTENTION_DENSE_INT32_LIMIT);
        }
    }
    if(reason != NULL && cap > 0)
        reason[0] = '\0';
    return true;
}

rocke_status_t rocke_attention_dense_nonpersist_grid(const rocke_attention_dense_spec_t* s,
                                                     bool lookahead,
                                                     int out[3])
{
    if(out == NULL || !divisors_ok(s))
        return ROCKE_ERR_VALUE;
    const DecodeInfo* d = find_decode(
        k_nonpersist_decodes, rocke_attention_dense_spec_resolved_nonpersist_decode(s, lookahead));
    if(d == NULL || d->grid == NULL)
        return ROCKE_ERR_VALUE;
    int64_t grid[3];
    d->grid(s, grid);
    for(int i = 0; i < 3; ++i)
        if(grid[i] < 1 || grid[i] > INT_MAX)
            return ROCKE_ERR_VALUE;
    for(int i = 0; i < 3; ++i)
        out[i] = (int)grid[i];
    return ROCKE_OK;
}

rocke_status_t
    rocke_attention_dense_persist_divisors(const rocke_attention_dense_spec_t* s,
                                           bool lookahead,
                                           const rocke_attention_dense_divisor_t* const** out,
                                           size_t* count)
{
    if(out == NULL || count == NULL || !divisors_ok(s))
        return ROCKE_ERR_VALUE;
    const DecodeInfo* d = find_decode(
        k_persist_decodes, rocke_attention_dense_spec_resolved_persist_decode(s, lookahead));
    if(d == NULL)
        return ROCKE_ERR_VALUE;
    *out = d->divisors;
    *count = 0;
    while(*count < ROCKE_DENSE_MAX_FASTDIVISORS && d->divisors[*count] != NULL)
        ++*count;
    return ROCKE_OK;
}

bool rocke_attention_dense_fastdiv_values(const rocke_attention_dense_spec_t* s,
                                          bool lookahead,
                                          const char* arch,
                                          rocke_attention_dense_fastdiv_values_t* out,
                                          char* reason,
                                          size_t cap)
{
    if(out == NULL || arch == NULL || !divisors_ok(s))
        ROCKE_SPEC_FAIL(reason, cap, "attention dense fast division arguments are NULL or invalid");
    *out = {};
    const DecodeInfo* d = find_decode(
        k_persist_decodes, rocke_attention_dense_spec_resolved_persist_decode(s, lookahead));
    if(d == NULL)
        ROCKE_SPEC_FAIL(reason, cap, "attention dense persistent decode is unknown");
    const ExactProduct work({dense_nqb(s), s->num_query_heads, s->batch});
    const ExactProduct heads({dense_gqa(s), s->num_query_heads});
    const ExactProduct& bound = d->gqa_head_bound && heads.compare(work) > 0 ? heads : work;
    if(bound.at_least(ROCKE_DENSE_FASTDIV_DIVIDEND_LIMIT))
    {
        char num[64];
        bound.str(num, sizeof(num));
        ROCKE_SPEC_FAIL(reason,
                        cap,
                        "%s attention_dense: persistent decode dividend bound %s "
                        "(the work-item count nqb*Hq*B, or the decode's own) must be below "
                        "2**30 for the work decode's fast division",
                        arch,
                        num);
    }
    for(size_t i = 0; i < ROCKE_DENSE_MAX_FASTDIVISORS && d->divisors[i] != NULL; ++i)
    {
        const rocke_attention_dense_divisor_t* field = d->divisors[i];
        /* fastdiv_kernargs currently serves aligned runtime shapes: its nqb
         * divisor uses floor, independently of the ceil work-count bound. */
        const int64_t value = field == &k_batch   ? s->batch
                              : field == &k_heads ? s->num_query_heads
                              : field == &k_gqa   ? dense_gqa(s)
                                                  : rocke_floor_div(s->seqlen_q, s->block_m);
        uint64_t magic;
        int shift;
        if(value < 1 || value > INT_MAX
           || !rocke_calculate_magic_numbers(NULL, (int)value, &magic, &shift))
            ROCKE_SPEC_FAIL(reason, cap, "attention dense fast division needs positive divisors");
        out->magic[i]
            = (int32_t)(magic >= 2147483648ULL ? (int64_t)magic - 4294967296LL : (int64_t)magic);
        out->shift[i] = shift;
        ++out->count;
    }
    if(reason != NULL && cap > 0)
        reason[0] = '\0';
    return true;
}

bool rocke_attention_dense_packed_launch_strides(const rocke_attention_dense_spec_t* s,
                                                 int32_t out[ROCKE_DENSE_STRIDE_COUNT],
                                                 char* reason,
                                                 size_t cap)
{
    if(s == NULL || out == NULL)
        ROCKE_SPEC_FAIL(reason, cap, "attention dense packed strides are NULL");
    /* q, k, v, o: their heads and sequence lengths. */
    const int64_t heads[4]
        = {s->num_query_heads, s->num_kv_heads, s->num_kv_heads, s->num_query_heads};
    const int64_t seqlens[4] = {s->seqlen_q, s->seqlen_kv, s->seqlen_kv, s->seqlen_q};
    const int64_t d = s->head_size;
    for(int t = 0; t < 4; ++t)
    {
        /* Packed [B, S, H, D] strides in (batch, head, token) order. */
        const int64_t packed[3] = {seqlens[t] * heads[t] * d, d, heads[t] * d};
        const int64_t extent[3] = {s->batch, heads[t], seqlens[t]};
        for(int a = 0; a < 3; ++a)
        {
            /* An extent-1 axis is never stepped: batch and head 0, token D. */
            const int64_t value = extent[a] == 1 ? (a == 2 ? d : 0) : packed[a];
            if(value > INT32_MAX)
                ROCKE_SPEC_FAIL(reason,
                                cap,
                                "%s=%lld is at or past 2^31; the dense stride kernargs are i32",
                                ROCKE_DENSE_STRIDE_PARAMS[3 * t + a],
                                (long long)value);
            out[3 * t + a] = (int32_t)value;
        }
    }
    if(reason != NULL && cap > 0)
        reason[0] = '\0';
    return true;
}

bool rocke_attention_dense_check_kv_segments(const rocke_attention_dense_spec_t* s,
                                             int segments,
                                             bool emit_lse,
                                             bool additive_bias,
                                             char* reason,
                                             size_t cap)
{
    if(s == NULL)
        ROCKE_SPEC_FAIL(reason, cap, "attention dense spec is NULL");
    if(segments < 1 || segments > ROCKE_DENSE_MAX_KV_SEGMENTS)
        ROCKE_SPEC_FAIL(reason,
                        cap,
                        "kv_segments must be an int in [1, %d], got %d",
                        ROCKE_DENSE_MAX_KV_SEGMENTS,
                        segments);
    if(segments > 1
       && (s->persistent || s->sliding_window || s->use_sinks || emit_lse || additive_bias
           || s->ragged || s->varlen || s->paged))
        ROCKE_SPEC_FAIL(reason,
                        cap,
                        "kv_segments > 1 runs on the default grid only, without sliding window, "
                        "sinks, LSE output, additive bias, ragged, varlen or paged");
    if(segments > 1)
    {
        const ExactProduct extent(
            {s->batch, s->seqlen_q, s->num_query_heads, s->head_size, segments});
        if(extent.at_least(ROCKE_ATTENTION_DENSE_INT32_LIMIT))
        {
            char num[64];
            extent.str(num, sizeof(num));
            ROCKE_SPEC_FAIL(reason,
                            cap,
                            "kv_segments=%d workspace extent is %s elements, at or past the "
                            "32-bit addressing limit (%lld)",
                            segments,
                            num,
                            ROCKE_ATTENTION_DENSE_INT32_LIMIT);
        }
    }
    if(reason != NULL && cap > 0)
        reason[0] = '\0';
    return true;
}

namespace rocke_dense_detail
{
rocke_status_t
    grid(const rocke_attention_dense_spec_t* base, bool lookahead, int kv_segments, int out[3])
{
    if(base == NULL || out == NULL)
        return ROCKE_ERR_VALUE;
    if(base->persistent)
    {
        out[0] = base->num_persistent;
        out[1] = 1;
        out[2] = 1;
        return ROCKE_OK;
    }
    int g[3];
    if(rocke_attention_dense_nonpersist_grid(base, lookahead, g) != ROCKE_OK)
        return ROCKE_ERR_VALUE;
    const int64_t x = (int64_t)g[0] * kv_segments;
    if(x < 1 || x > INT_MAX)
        return ROCKE_ERR_VALUE;
    out[0] = (int)x;
    out[1] = g[1];
    out[2] = g[2];
    return ROCKE_OK;
}

rocke_status_t block(const rocke_attention_dense_spec_t* base, int out[3])
{
    if(base == NULL || out == NULL)
        return ROCKE_ERR_VALUE;
    const int64_t threads = rocke_attention_dense_spec_num_waves(base) * 64LL;
    if(threads < 1 || threads > INT_MAX)
        return ROCKE_ERR_VALUE;
    out[0] = (int)threads;
    out[1] = 1;
    out[2] = 1;
    return ROCKE_OK;
}

std::string partial_tile_reason(const rocke_attention_dense_spec_t* base)
{
    return ::partial_tile_reason(base);
}
} // namespace rocke_dense_detail

bool rocke_attention_dense_check_additive_bias_reach(const rocke_attention_dense_spec_t* s,
                                                     int32_t batch_stride,
                                                     int32_t head_stride,
                                                     int32_t row_stride,
                                                     uint64_t backed_elements,
                                                     char* reason,
                                                     size_t cap)
{
    if(!s || s->seqlen_kv <= 0)
        ROCKE_SPEC_FAIL(reason, cap, "additive_bias requires positive dense extents");
    const int extents[] = {s->batch, s->num_query_heads, s->seqlen_q};
    const int32_t strides[] = {batch_stride, head_stride, row_stride};
    int64_t last = s->seqlen_kv - 1; // key stride is one
    for(int i = 0; i < 3; ++i)
    {
        if(extents[i] <= 0 || strides[i] < 0)
            ROCKE_SPEC_FAIL(
                reason, cap, "additive_bias requires positive extents and nonnegative strides");
        // Each product fits int64. Reject before summing another axis.
        last += static_cast<int64_t>(extents[i] - 1) * strides[i];
        if(last > INT32_MAX)
            ROCKE_SPEC_FAIL(reason, cap, "additive_bias element index exceeds i32 addressing");
    }
    if(static_cast<uint64_t>(last) >= backed_elements)
        ROCKE_SPEC_FAIL(reason, cap, "additive_bias strides exceed backing storage");
    if(reason && cap)
        reason[0] = '\0';
    return true;
}

// Canonical dtype key of `name` (Python's normalize_dtype), or "NULL" for a NULL name.
static const char* canonical_dtype(const char* name, char* scratch, size_t scratch_cap)
{
    return name != NULL ? rocke_normalize_dtype(name, scratch, scratch_cap) : "NULL";
}

bool rocke_attention_dense_validate_paged_launch(const rocke_attention_dense_spec_t* s,
                                                 const rocke_attention_dense_paged_launch_t* launch,
                                                 bool validate_contents,
                                                 char* reason,
                                                 size_t cap)
{
    if(s == NULL)
        ROCKE_SPEC_FAIL(reason, cap, "attention dense spec is NULL");
    if(s->paged && launch == NULL)
        ROCKE_SPEC_FAIL(reason, cap, "paged=True requires block_tables and kv_lens");
    if(!s->paged && launch != NULL)
        ROCKE_SPEC_FAIL(reason, cap, "block_tables/kv_lens provided but spec.paged is False");
    if(!s->paged)
    {
        if(reason != NULL && cap > 0)
            reason[0] = '\0';
        return true;
    }
    if(s->batch <= 0 || s->seqlen_kv <= 0 || s->block_size <= 0 || s->num_kv_blocks <= 0)
        ROCKE_SPEC_FAIL(
            reason,
            cap,
            "paged spec has non-positive batch, seqlen_kv, block_size, or num_kv_blocks");
    const int64_t n_pages
        = (static_cast<int64_t>(s->seqlen_kv) + s->block_size - 1) / s->block_size;
    if(launch->block_tables_rows != s->batch || launch->block_tables_cols < n_pages)
        ROCKE_SPEC_FAIL(reason,
                        cap,
                        "paged block_tables shape (%d, %d) must be [batch=%d, >= %lld pages] "
                        "(the kernel reads that many entries)",
                        launch->block_tables_rows,
                        launch->block_tables_cols,
                        s->batch,
                        static_cast<long long>(n_pages));
    if(launch->kv_lens_len != s->batch)
        ROCKE_SPEC_FAIL(reason,
                        cap,
                        "paged kv_lens shape (%d,) must be [batch=%d]",
                        launch->kv_lens_len,
                        s->batch);
    // Per array: canonical dtype, then device (-1 denotes host; otherwise the K
    // device), then innermost stride. Alias spellings share one dtype rule.
    const struct
    {
        const char* name;
        const char* dtype;
        int inner_stride;
        int device;
    } arrays[2] = {
        {"block_tables",
         launch->block_tables_dtype,
         launch->block_tables_inner_stride,
         launch->block_tables_device},
        {"kv_lens", launch->kv_lens_dtype, launch->kv_lens_inner_stride, launch->kv_lens_device}};
    char k_device[16];
    if(launch->k_device < 0)
        strcpy(k_device, "None");
    else
        snprintf(k_device, sizeof(k_device), "%d", launch->k_device);
    for(const auto& a : arrays)
    {
        char scratch[64];
        const char* dtype = canonical_dtype(a.dtype, scratch, sizeof(scratch));
        if(a.dtype == NULL || strcmp(dtype, ROCKE_DTYPE_I32) != 0)
            ROCKE_SPEC_FAIL(reason, cap, "paged %s dtype must be int32, got %s", a.name, dtype);
        if(a.device < 0)
            ROCKE_SPEC_FAIL(reason, cap, "paged %s must be a GPU array", a.name);
        if(a.device != launch->k_device)
            ROCKE_SPEC_FAIL(reason,
                            cap,
                            "paged %s must be on the K/V device %s, got %d",
                            a.name,
                            k_device,
                            a.device);
        if(a.inner_stride != 1)
            ROCKE_SPEC_FAIL(reason, cap, "paged %s innermost stride must be 1", a.name);
    }
    if(launch->block_table_stride < launch->block_tables_cols
       || launch->block_table_stride > INT32_MAX)
        ROCKE_SPEC_FAIL(
            reason, cap, "paged block_tables row stride must be non-overlapping and fit int32");
    const int want[4] = {s->num_kv_blocks, s->block_size, s->num_kv_heads, s->head_size};
    const struct
    {
        const char* name;
        const int* shape;
        bool contiguous;
        const char* dtype;
        int device;
    } caches[2] = {{"k", launch->k_shape, launch->k_contiguous, launch->k_dtype, launch->k_device},
                   {"v", launch->v_shape, launch->v_contiguous, launch->v_dtype, launch->v_device}};
    char spec_scratch[64];
    const char* spec_dtype = canonical_dtype(s->dtype, spec_scratch, sizeof(spec_scratch));
    for(const auto& c : caches)
    {
        if(c.shape[0] != want[0] || c.shape[1] != want[1] || c.shape[2] != want[2]
           || c.shape[3] != want[3])
            ROCKE_SPEC_FAIL(
                reason,
                cap,
                "paged %s cache shape (%d, %d, %d, %d) != spec-derived "
                "[num_kv_blocks, block_size, num_kv_heads, head_size]=(%d, %d, %d, %d); "
                "a mismatch mis-sizes the buffer-resource bound and can read OOB",
                c.name,
                c.shape[0],
                c.shape[1],
                c.shape[2],
                c.shape[3],
                want[0],
                want[1],
                want[2],
                want[3]);
        if(!c.contiguous)
            ROCKE_SPEC_FAIL(reason,
                            cap,
                            "paged %s cache must be contiguous: the kernel bakes its layout",
                            c.name);
        if(c.device < 0 || c.device != launch->k_device)
        {
            char got[16];
            if(c.device < 0)
                strcpy(got, "None");
            else
                snprintf(got, sizeof(got), "%d", c.device);
            ROCKE_SPEC_FAIL(reason,
                            cap,
                            "paged %s cache must be a GPU array on the K device %s, got %s",
                            c.name,
                            k_device,
                            got);
        }
        char cache_scratch[64];
        const char* cache_dtype = canonical_dtype(c.dtype, cache_scratch, sizeof(cache_scratch));
        if(c.dtype == NULL || s->dtype == NULL || strcmp(cache_dtype, spec_dtype) != 0)
            ROCKE_SPEC_FAIL(reason,
                            cap,
                            "paged %s cache dtype %s must be %s (the spec dtype): "
                            "the buffer bound assumes its element size",
                            c.name,
                            cache_dtype,
                            spec_dtype);
    }
    if(validate_contents)
    {
        if(launch->kv_lens_host == NULL || launch->block_tables_host == NULL)
            ROCKE_SPEC_FAIL(reason,
                            cap,
                            "paged contents validation requires host-visible kv_lens and "
                            "block_tables");
        for(int i = 0; i < s->batch; ++i)
        {
            const int32_t kv_len = launch->kv_lens_host[i];
            if(kv_len != s->seqlen_kv)
                ROCKE_SPEC_FAIL(
                    reason,
                    cap,
                    "paged kv_lens[%d]=%d != seqlen_kv=%d; the kernel reads all seqlen_kv "
                    "tiles, so a mismatched kv_len leaves uncovered tiles reading page 0 or "
                    "drops keys -> silently wrong output",
                    i,
                    kv_len,
                    s->seqlen_kv);
            const int32_t* row
                = launch->block_tables_host
                  + static_cast<size_t>(i) * static_cast<size_t>(launch->block_table_stride);
            for(int64_t p = 0; p < n_pages; ++p)
            {
                const int32_t bid = row[p];
                if(bid < 0 || bid >= s->num_kv_blocks)
                    ROCKE_SPEC_FAIL(
                        reason,
                        cap,
                        "paged block_tables[%d] physical block id %d outside "
                        "[0, num_kv_blocks=%d); a malformed entry reads a wrong page -> "
                        "silently wrong output",
                        i,
                        bid,
                        s->num_kv_blocks);
            }
        }
    }
    if(reason != NULL && cap > 0)
        reason[0] = '\0';
    return true;
}

namespace rocke_dense_detail
{
namespace
{
/* The shape kernargs, in signature order: name and the base field it reads. The
 * fallback for a baked non-persistent spec passes only the first three. */
constexpr struct
{
    const char* name;
    size_t offset;
} kShapeFields[] = {{"batch", offsetof(rocke_attention_dense_spec_t, batch)},
                    {"seqlen_q", offsetof(rocke_attention_dense_spec_t, seqlen_q)},
                    {"seqlen_kv", offsetof(rocke_attention_dense_spec_t, seqlen_kv)},
                    {"num_query_heads", offsetof(rocke_attention_dense_spec_t, num_query_heads)},
                    {"num_kv_heads", offsetof(rocke_attention_dense_spec_t, num_kv_heads)}};
constexpr size_t kShapeFieldCount = sizeof(kShapeFields) / sizeof(kShapeFields[0]);
constexpr size_t kBakedShapeFieldCount = 3;

int32_t shape_value(const rocke_attention_dense_spec_t& s, size_t i)
{
    int v;
    memcpy(&v, reinterpret_cast<const char*>(&s) + kShapeFields[i].offset, sizeof(v));
    return v;
}

size_t shape_field_count(const abi_t& abi)
{
    if(abi.runtime_shape)
        return kShapeFieldCount;
    return abi.baked_shape_fallback && !abi.base->persistent ? kBakedShapeFieldCount : 0;
}
} // namespace

rocke_status_t abi_runtime_param_fields(const abi_t& abi, rocke_attention_dense_fields_t* out)
{
    if(abi.base == NULL || out == NULL)
        return ROCKE_ERR_VALUE;
    *out = {};
    if(abi.runtime_shape)
        for(size_t i = 0; i < kShapeFieldCount; ++i)
            out->names[out->count++] = kShapeFields[i].name;
    return ROCKE_OK;
}

rocke_status_t abi_kernarg_fields(const abi_t& abi, rocke_attention_dense_fields_t* out)
{
    if(abi_runtime_param_fields(abi, out) != ROCKE_OK)
        return ROCKE_ERR_VALUE;
    if(!abi.runtime_shape)
    {
        for(size_t i = 0; i < shape_field_count(abi); ++i)
            out->names[out->count++] = kShapeFields[i].name;
    }
    else if(abi.base->persistent)
    {
        const rocke_attention_dense_divisor_t* const* fields;
        size_t count;
        if(rocke_attention_dense_persist_divisors(abi.base, abi.lookahead, &fields, &count)
           != ROCKE_OK)
            return ROCKE_ERR_VALUE;
        for(size_t i = 0; i < count; ++i)
        {
            out->names[out->count++] = fields[i]->magic_name;
            out->names[out->count++] = fields[i]->shift_name;
        }
    }
    return ROCKE_OK;
}

rocke_status_t abi_signature(rocke_arena_t* arena,
                             const abi_t& abi,
                             const rocke_sig_entry_t** items,
                             size_t* count)
{
    if(abi.base == NULL || items == NULL || count == NULL)
        return ROCKE_ERR_VALUE;
    const auto& b = *abi.base;
    rocke_attention_dense_fields_t fields;
    if(abi_kernarg_fields(abi, &fields) != ROCKE_OK)
        return ROCKE_ERR_VALUE;
    rocke_signature_builder_t sig;
    if(rocke_signature_builder_init(&sig, arena) != ROCKE_OK)
        return ROCKE_ERR_VALUE;
    const char* kv_dtype = abi.fp8_kv_dtype != NULL ? abi.fp8_kv_dtype : b.dtype;
    rocke_signature_builder_ptr(&sig, "q_ptr", b.dtype, "global");
    rocke_signature_builder_ptr(&sig, "k_ptr", kv_dtype, "global");
    rocke_signature_builder_ptr(&sig, "v_ptr", kv_dtype, "global");
    rocke_signature_builder_ptr(&sig, "o_ptr", b.dtype, "global");
    rocke_signature_builder_scalar(&sig, "scale", "f32");
    if(abi.fp8_kv_dtype != NULL)
    {
        rocke_signature_builder_scalar(&sig, "k_scale", "f32");
        rocke_signature_builder_scalar(&sig, "v_scale", "f32");
    }
    for(size_t i = 0; i < fields.count; ++i)
        rocke_signature_builder_scalar(&sig, fields.names[i], "i32");
    if(b.use_sinks)
        rocke_signature_builder_ptr(&sig, "sink_ptr", b.dtype, "global");
    if(b.use_alibi)
        rocke_signature_builder_ptr(&sig, "alibi_slopes_ptr", "f32", "global");
    if(abi.varlen_ptrs && b.varlen)
    {
        rocke_signature_builder_ptr(&sig, "cu_seqlens_q", "i32", "global");
        rocke_signature_builder_ptr(&sig, "cu_seqlens_kv", "i32", "global");
    }
    if(b.paged)
    {
        rocke_signature_builder_ptr(&sig, "block_tables", "i32", "global");
        rocke_signature_builder_ptr(&sig, "kv_lens", "i32", "global");
        rocke_signature_builder_scalar(&sig, "block_table_stride", "i32");
    }
    if(abi.emit_lse)
        rocke_signature_builder_ptr(&sig, "lse_ptr", "f32", "global");
    if(abi.kv_segments > 1)
        for(const char* name : ROCKE_DENSE_SEGMENT_PARAMS)
            rocke_signature_builder_ptr(&sig, name, "f32", "global");
    if(abi.use_additive_bias)
    {
        rocke_signature_builder_ptr(&sig, "additive_bias_ptr", "f32", "global");
        for(const char* name : ROCKE_DENSE_ADDITIVE_BIAS_STRIDE_PARAMS)
            rocke_signature_builder_scalar(&sig, name, "i32");
    }
    for(const char* name : ROCKE_DENSE_STRIDE_PARAMS)
        rocke_signature_builder_scalar(&sig, name, "i32");
    return rocke_signature_builder_build(&sig, items, count);
}

bool abi_runtime_args(const abi_t& abi,
                      rocke_attention_dense_runtime_args_t* out,
                      char* reason,
                      size_t cap)
{
    if(abi.base == NULL || out == NULL)
        ROCKE_SPEC_FAIL(reason, cap, "attention dense runtime args are NULL");
    const auto& b = *abi.base;
    *out = {};
    for(size_t i = 0; i < shape_field_count(abi); ++i)
        out->items[out->count++] = {kShapeFields[i].name, shape_value(b, i)};
    if(b.persistent && abi.runtime_shape)
    {
        rocke_attention_dense_fastdiv_values_t pairs;
        if(!rocke_attention_dense_fastdiv_values(&b, abi.lookahead, abi.arch, &pairs, reason, cap))
        {
            *out = {};
            return false;
        }
        const rocke_attention_dense_divisor_t* const* divisors;
        size_t n;
        if(rocke_attention_dense_persist_divisors(&b, abi.lookahead, &divisors, &n) != ROCKE_OK)
            ROCKE_SPEC_FAIL(reason, cap, "attention dense persistent decode is unknown");
        for(size_t i = 0; i < n; ++i)
        {
            out->items[out->count++] = {divisors[i]->magic_name, pairs.magic[i]};
            out->items[out->count++] = {divisors[i]->shift_name, pairs.shift[i]};
        }
    }
    int32_t strides[ROCKE_DENSE_STRIDE_COUNT];
    if(!rocke_attention_dense_packed_launch_strides(&b, strides, reason, cap))
    {
        *out = {};
        return false;
    }
    for(int i = 0; i < ROCKE_DENSE_STRIDE_COUNT; ++i)
        out->items[out->count++] = {ROCKE_DENSE_STRIDE_PARAMS[i], strides[i]};
    if(reason != NULL && cap > 0)
        reason[0] = '\0';
    return true;
}
} // namespace rocke_dense_detail

bool rocke_attention_dense_fp8_kv_chunks_per_thread(
    int block_n, int head_size, int threads, int* out_chunks, char* reason, size_t reason_cap)
{
    const int64_t total = static_cast<int64_t>(block_n) * static_cast<int64_t>(head_size);
    const int64_t stride = static_cast<int64_t>(threads) * ROCKE_ATTENTION_DENSE_FP8_KV_CHUNK_ELEMS;
    if(block_n <= 0 || head_size <= 0 || threads <= 0 || total % stride != 0
       || total / stride > INT_MAX)
    {
        if(out_chunks != NULL)
            *out_chunks = 0;
        ROCKE_SPEC_FAIL(reason,
                        reason_cap,
                        "fp8 KV sync loader: block_n*head_size=%lld must be divisible by "
                        "threads*%d=%lld (block_n=%d, head_size=%d, threads=%d); a tail chunk "
                        "would need a bounds guard the loader does not emit",
                        static_cast<long long>(total),
                        ROCKE_ATTENTION_DENSE_FP8_KV_CHUNK_ELEMS,
                        static_cast<long long>(stride),
                        block_n,
                        head_size,
                        threads);
    }
    if(out_chunks != NULL)
        *out_chunks = static_cast<int>(total / stride);
    if(reason != NULL && reason_cap > 0)
        reason[0] = '\0';
    return true;
}
